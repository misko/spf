"""Reconstruct an individual Pi PF trial from its schedules, frames and monitor samples."""

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict, deque
import csv
from itertools import pairwise
import json
import math
from pathlib import Path
import re
import shlex


PERIOD_NS = 250_000_000
MINUTE_NS = 60_000_000_000
IQ_BYTES = 4 * 1024 * 1024
SHA256 = re.compile(r"[0-9a-f]{64}")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def json_lines(path, *, allow_partial=False):
    with path.open() as stream:
        return [json.loads(line) for line in stream if not allow_partial or line.endswith("\n")]


def optional_json_lines(path):
    return json_lines(path, allow_partial=True) if path.exists() else None


def grouped(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def percentiles(values, scale=1):
    values = sorted(value / scale for value in values)
    if not values:
        return None
    result = {}
    for label, fraction in (("min", 0), ("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1)):
        position = (len(values) - 1) * fraction
        left = int(position)
        right = min(left + 1, len(values) - 1)
        result[label] = values[left] + (values[right] - values[left]) * (position - left)
    return result


def only(events, kind, capture_id):
    matching = events[kind]
    check(len(matching) == 1, f"{capture_id}: expected one {kind} event, got {len(matching)}")
    return matching[0]


def verify_oneblock_credits(records, slots, window, stalls, capacity):
    """Replay radio ownership, snapshot FIFO and serial processing from raw events."""
    queue = deque()
    phase = {}
    acquisition = processing = None

    def state():
        head = queue[0] if queue else None
        return dict(pending_capture_id=acquisition, pending_state=phase.get(acquisition),
                    processing_capture_id=processing, downstream_count=len(queue),
                    downstream_head_id=head, downstream_head_state=phase.get(head))

    previous_time = window["start_ns"]
    for event in records:
        kind, capture_id, at = (event[key] for key in ("event", "capture_id", "at_ns"))
        check(previous_time <= at <= window["drained_ns"], "Admission event timestamps are out of order")
        previous_time = at
        if kind == "opportunity":
            tick = event["tick"]
            slot = slots[tick]
            check(all(slot[key] == value for key, value in state().items()), f"{tick}: incorrect prior ownership")
            if any(start <= tick < end for start, end in stalls):
                expected = "deliberate_skip"
            elif at >= slot["expires_ns"]:
                expected = "expired"
            elif acquisition is not None:
                expected = "busy"
            elif len(queue) + int(processing is not None) == capacity:
                expected = "downstream_full"
            else:
                expected = "admitted"
                acquisition = capture_id
                queue.append(capture_id)
                phase[capture_id] = "reserved"
            check(event["outcome"] == expected, f"{tick}: outcome differs from reconstructed ownership")
        elif kind == "capture_call":
            check(acquisition == capture_id and phase.get(capture_id) in {"reserved", "capturing"},
                  f"{capture_id}: called receiver without acquisition ownership")
            phase[capture_id] = "capturing"
        elif kind == "acquisition_release":
            check(acquisition == capture_id and phase.get(capture_id) == "capturing",
                  f"{capture_id}: released unowned acquisition")
            phase[capture_id] = "preparing"
            acquisition = None
        elif kind in {"capture_return", "pair_ready"}:
            check(phase.get(capture_id) == "preparing", f"{capture_id}: snapshot ready before acquisition release")
            if kind == "pair_ready":
                phase[capture_id] = "ready"
        elif kind in {"ready_expired", "claim"}:
            check(queue and queue[0] == capture_id and phase.get(capture_id) == "ready" and processing is None,
                  f"{capture_id}: skipped snapshot FIFO or overlapped processing")
            queue.popleft()
            del phase[capture_id]
            if kind == "claim":
                processing = capture_id
        elif kind == "processing_done":
            check(processing == capture_id, f"{capture_id}: released unowned processing slot")
            processing = None
        elif kind == "drained":
            check(acquisition is None and processing is None and not queue, "Drain left in-flight jobs")
        else:
            check(kind == "window_closed", f"Unknown admission event: {kind}")
        check(len(queue) + int(processing is not None) <= capacity
              and all(event[key] == value for key, value in state().items()),
              f"{event['seq']}: incorrect ownership state after {kind}")


def verify_likelihoods(row, capture_id):
    for name in ("single_likelihoods", "paired_likelihoods"):
        heads = row[name]
        check(len(heads) == 2 and all(
            len(head) == 65 and all(math.isfinite(value) and value >= 0 for value in head)
            and abs(math.fsum(head) - 1) < 1.1e-5 for head in heads
        ), f"{capture_id}: invalid {name}")


def verify_frame(row, events, opportunity, ready, returns):
    capture_id = opportunity["capture_id"]
    claim = only(events, "claim", capture_id)
    done = only(events, "processing_done", capture_id)
    check(row["status"] == "ok" and row["frame"] == claim["frame"] == done["frame"]
          and row["epoch"] == opportunity["epoch"]
          and row["warmup"] is (row["epoch"] == "warmup")
          and row["admission_tick"] == row["slot"] == opportunity["tick"]
          and row["due_ns"] == opportunity["due_ns"]
          and row["dispatch_ns"] == opportunity["decision_ns"]
          and row["capture_ready_ns"] == ready["at_ns"]
          and row["claim_ns"] == claim["at_ns"], f"{capture_id}: frame/admission lineage")
    milestones = [row[key] for key in (
        "due_ns", "dispatch_ns", "capture_ready_ns", "claim_ns", "render_start_ns",
        "pair_ready_ns", "nn_start_ns", "forward_done_ns", "wrapper_done_ns",
        "checks_done_ns", "finish_ns",
    )]
    check(all(left <= right for left, right in pairwise(milestones))
          and row["nn_start_ns"] < row["forward_done_ns"]
          and row["archive_done_ns"] <= row["checks_done_ns"]
          and row["finish_ns"] <= done["at_ns"], f"{capture_id}: processing stage order")
    check(len(row["radios"]) == 2, f"{capture_id}: expected two frame radios")
    for ridx, radio in enumerate(row["radios"]):
        returned = returns[ridx]
        check(radio["start_ns"] == returned["receiver_start_ns"] and all(
            radio[key] == returned[key] for key in (
                "iq_sha256", "refill_ns", "complex64_bytes", "transport_iq_bytes",
            )
        ), f"{capture_id}: frame/receiver {ridx} lineage")
    verify_likelihoods(row, capture_id)
    for key in ("mean", "variance"):
        check(len(row[key]) == 2 and all(math.isfinite(value) for value in row[key]),
              f"{capture_id}: invalid PF {key}")
    return done["at_ns"]


def verify_capture(opportunity, events, row, hashes, serials):
    capture_id = opportunity["capture_id"]
    calls = {event["receiver"]: event for event in events["capture_call"]}
    returns = {event["receiver"]: event for event in events["capture_return"]}
    check(set(calls) == set(returns) == {0, 1}
          and len(events["capture_call"]) == len(events["capture_return"]) == 2,
          f"{capture_id}: expected one call and one return for each radio")
    ready = only(events, "pair_ready", capture_id)
    for ridx, returned in returns.items():
        check(calls[ridx]["serial"] == serials[ridx], f"{capture_id}: receiver identity changed")
        check(opportunity["decision_ns"] <= calls[ridx]["at_ns"] <= returned["receiver_start_ns"]
              < returned["refill_ns"] <= returned["at_ns"] <= ready["at_ns"],
              f"{capture_id}: noncausal radio timing")
        digest = returned["iq_sha256"]
        check(SHA256.fullmatch(digest) and digest not in hashes
              and returned["transport_iq_bytes"] == IQ_BYTES
              and returned["complex64_bytes"] == 2 * IQ_BYTES,
              f"{capture_id}: repeated or malformed radio IQ")
        hashes.add(digest)
    if row is None:
        expired = only(events, "ready_expired", capture_id)
        check(expired["at_ns"] >= ready["at_ns"] + PERIOD_NS
              and not events["claim"] and not events["processing_done"],
              f"{capture_id}: expired result used or expired too early")
        done = None
    else:
        check(not events["ready_expired"], f"{capture_id}: expired result reached PF")
        done = verify_frame(row, events, opportunity, ready, returns)
    starts = [returned["receiver_start_ns"] for returned in returns.values()]
    return ready["at_ns"], done, starts


def verify_windows(windows, opportunities, events, frames, ticks, warmup, serials, trial):
    measured = [row for row in opportunities if row["epoch"] == "measured"]
    check(len(measured) == ticks and len(frames) >= warmup, "Incorrect measured schedule or warmup length")
    check([row["frame"] for row in frames] == list(range(len(frames)))
          and [row["warmup"] for row in frames] == [True] * warmup + [False] * (len(frames) - warmup),
          "Frame indices or warmup transitions do not match the processing sequence")
    indexed_frames = {row["capture_id"]: row for row in frames}
    check(len(indexed_frames) == len(frames), "Frame capture IDs repeat")
    check(all(a["finish_ns"] < b["nn_start_ns"] for a, b in pairwise(frames)),
          "The serial causal model/PF sequence overlapped or ran out of order")
    epochs = ["warmup", "measured"] if warmup else ["measured"]
    check([window["epoch"] for window in windows] == epochs, "Missing or unexpected windows")
    check(all(row["epoch"] in epochs for row in opportunities + events + frames), "Unexpected evidence epoch")
    captured = {}
    hashes = set()
    for window in windows:
        epoch = window["epoch"]
        start, end, drain = (window[key] for key in ("start_ns", "end_ns", "drained_ns"))
        check(start < end <= window["clock_closed_ns"] <= drain and window["error"] is None,
              f"{epoch}: abort, close or drain mismatch")
        check(window["drain_ns"] == drain - end and all(window[key] is None for key in (
            "pending_capture_id", "pending_state", "processing_capture_id",
        )), f"{epoch}: pending work at drain")
        if epoch == "measured":
            check(end - start == ticks * PERIOD_NS, "Incorrect absolute measured-window duration")
        slots = [row for row in opportunities if row["epoch"] == epoch]
        records = [row for row in events if row["epoch"] == epoch]
        check([event["seq"] for event in records] == list(range(len(records))), f"{epoch}: event sequence gap")
        kinds = grouped(records, "event")
        check(not kinds["capture_error"] and not kinds["aborted"], f"{epoch}: error in raw admission events")
        check(only(kinds, "window_closed", epoch)["at_ns"] == window["clock_closed_ns"]
              and only(kinds, "drained", epoch)["at_ns"] == drain, f"{epoch}: close or drain event mismatch")
        check(len(kinds["opportunity"]) == len(slots) == window["opportunity_count"],
              f"{epoch}: missing opportunity rows")
        by_capture = grouped((event for event in records if event["capture_id"] is not None), "capture_id")
        outcomes = Counter()
        for tick, (slot, event) in enumerate(zip(slots, kinds["opportunity"], strict=True)):
            due = start + tick * PERIOD_NS
            outcome = slot["outcome"]
            capture_id = slot["capture_id"]
            expected_id = f"{epoch}:{tick}" if outcome == "admitted" else None
            check(slot["tick"] == event["tick"] == tick and slot["due_ns"] == due
                  and slot["expires_ns"] == due + PERIOD_NS and capture_id == event["capture_id"] == expected_id
                  and due <= slot["decision_ns"] == event["at_ns"]
                  and outcome == event["outcome"]
                  and outcome in {"admitted", "expired", "busy", "deliberate_skip", "downstream_full"},
                  f"{epoch}:{tick}: invalid tick evidence")
            outcomes[outcome] += 1
            if outcome == "admitted":
                check(slot["decision_ns"] < min(slot["expires_ns"], end + 1),
                      f"{capture_id}: reservation was late")
                row = indexed_frames.get(capture_id)
                captured[capture_id] = verify_capture(slot, grouped(by_capture.pop(capture_id), "event"),
                                                       row, hashes, serials)
            elif outcome == "expired":
                check(slot["decision_ns"] >= slot["expires_ns"], f"{epoch}:{tick}: early tick expiry")
        check(not by_capture, f"{epoch}: capture event attributed to a skipped or unknown tick")
        check(all(count == window.get(outcome, 0) for outcome, count in outcomes.items())
              and outcomes["admitted"] == len(kinds["processing_done"]) + len(kinds["ready_expired"])
              and len(kinds["processing_done"]) == window["completed"] == window["claimed"]
              and len(kinds["ready_expired"]) == window["expired_ready"]
              and window["receiver_calls"] == [outcomes["admitted"]] * 2,
              f"{epoch}: raw and summary counters differ")
        if trial:
            capacity = trial["downstream_capacity"]
            check(capacity in {2, 3} and capacity == window["downstream_capacity"], "Unexpected downstream capacity")
            verify_oneblock_credits(records, slots, window, trial["stalls"] if epoch == "measured" else [], capacity)
    check(all(capture_id in captured for capture_id in indexed_frames), "Frame with no admission")
    return captured


def verify_lifecycle(run, captures, events, frames, trial):
    trace = json_lines(run / "lifecycle.jsonl")
    kinds = grouped(trace, "event")
    start, end = (only(kinds, name, run.name) for name in ("run_start", "run_end"))
    check(start["session_id"] == end["session_id"] == trial["session_id"] and end["status"] == "ok"
          and not kinds["run_error"], "Lifecycle session did not finish cleanly")
    check(trial["requested_kernel_buffers"] == 1 and trial["restored_kernel_buffers"] == 4,
          "Incorrect requested and restored kernel buffer counts")
    for name, count in (("configure_kernel_buffers_end", 1), ("restore_kernel_buffers_end", 4)):
        changes = kinds[name]
        check(len(changes) == 2 and {row["receiver"] for row in changes} == {0, 1}
              and all(row["count"] == count and row["return_code"] == 0 and row["status"] == "ok"
                      for row in changes), f"Incomplete {name} lifecycle evidence")
    release = grouped(kinds["acquisition_release"], "capture_id")
    admission = {row["capture_id"]: row["at_ns"] for row in events if row["event"] == "acquisition_release"}
    check(release.keys() == admission.keys() == captures.keys(), "Missing or unadmitted acquisition release")
    publications = grouped(kinds["handoff_publish"], "capture_id")
    check(publications.keys() == captures.keys(), "Missing or unadmitted owned IQ publication")
    reads = []
    for name in ("read_begin", "read_end"):
        actual = grouped((row for row in kinds[name] if row["capture_id"] != "prime"), "capture_id")
        check(actual.keys() == captures.keys(), f"Missing or unadmitted native {name}")
        reads.append(actual)
    read_begins, read_ends = reads
    read_windows = {}
    for capture_id, at in admission.items():
        check(only(release, capture_id, capture_id)["at_ns"] == at <= captures[capture_id][0],
              f"{capture_id}: inconsistent acquisition release time")
        pair = publications[capture_id]
        check(len(pair) == 2 and {row["receiver"] for row in pair} == {0, 1}
              and all(row["owned"] and not row["writeable"] and row["at_ns"] <= at for row in pair),
              f"{capture_id}: missing owned pair before acquisition released")
        begins, ends = read_begins[capture_id], read_ends[capture_id]
        check(len(begins) == len(ends) == 2
              and {row["receiver"] for row in begins} == {row["receiver"] for row in ends} == {0, 1}
              and all(row["bytes_returned"] == IQ_BYTES and row["status"] == "ok" for row in ends),
              f"{capture_id}: missing native full-block read evidence")
        ordered_begins, ordered_ends = (sorted(rows, key=lambda row: row["receiver"]) for rows in (begins, ends))
        timing = [(begin["at_ns"], end["at_ns"]) for begin, end in zip(ordered_begins, ordered_ends, strict=True)]
        check(all(begin < end <= at for begin, end in timing), f"{capture_id}: invalid native read interval")
        read_windows[capture_id] = timing
    updates = grouped(kinds["pf_update"], "capture_id")
    check(updates.keys() == {row["capture_id"] for row in frames}, "Missing or extra causal PF update")
    for row in frames:
        capture_id = row["capture_id"]
        update = only(updates, capture_id, capture_id)
        check(update["frame"] == row["frame"] and row["checks_done_ns"] <= update["at_ns"] <= row["finish_ns"],
              f"{capture_id}: mismatched PF update")
        check(all(radio["start_ns"] <= begin < end == radio["native_refill_ns"] <= radio["refill_ns"]
                  for radio, (begin, end) in zip(row["radios"], read_windows[capture_id], strict=True)),
              f"{capture_id}: mismatched frame and native read times")
    return admission, updates, read_windows


def dma_age_ns(row, read_windows):
    timing = read_windows[row["capture_id"]]
    finished = row["finish_ns"]
    return finished - min(end for _, end in timing), finished - min(begin for begin, _ in timing)


def verify_archive(run, rows, summary, record, capacity):
    hashes_file = run / "archive_hashes.json"
    check(summary["recorded_and_verified"] is record, "Wrong recording state")
    command = run.with_name(run.name + ".command.txt")
    if command.exists():
        check(("--record" in shlex.split(command.read_text())) is record, "Recorded launch has wrong IQ archive option")
    if not record:
        check(not hashes_file.exists() and not (run / "iq.zarr").exists() and "archive" not in summary,
              "Recording-off evidence includes an IQ archive")
        return {"recording": False, "archive_present_in_evidence": False}
    expected = [dict(frame=row["frame"], capture_id=row["capture_id"], receiver=ridx,
                     sha256=radio["iq_sha256"])
                for row in rows for ridx, radio in enumerate(row["radios"])]
    archive = summary["archive"]
    check(json.loads(hashes_file.read_text()) == expected and archive["verified_iq_arrays"] == len(expected)
          and archive["written_frames"] == list(range(len(rows)))
          and archive["capacity_per_receiver"] == capacity
          and archive["unwritten_tail_timestamp_fill_verified"] and archive["allocated_bytes"] > 0,
          "Closed and reopened archive evidence differs from live frames")
    check(len(archive["geometry"]) == 2 and all(
        geometry["shape"] == [capacity, 2, 524_288] and geometry["dtype"] == "<c8"
        for geometry in archive["geometry"]
    ), "Closed and reopened archive geometry differs from the trial")
    return {"recording": True, "reopened_iq_arrays": len(expected), "allocated_bytes": archive["allocated_bytes"]}


def monitor_stats(path, start, end, completed):
    with path.open() as stream:
        samples = list(csv.DictReader(stream, delimiter="\t"))
    clock = lambda sample: int(sample["monotonic_ns"])
    check(all(clock(a) < clock(b) for a, b in pairwise(samples)), "Monitor clock moved backward")
    measured = [sample for sample in samples if start <= clock(sample) < end]
    check(len(measured) >= 2, "Too few post-warmup monitor samples")
    cpu = []
    finishes = [row["finish_ns"] for row in completed]
    sampled_ns = cpu_ns = counted_frames = 0
    for first, last in pairwise(measured):
        left, right = (int(sample["main_cpu_ticks"]) for sample in (first, last))
        ticks_per_second = int(first["clock_ticks_per_second"])
        check(ticks_per_second > 0 and ticks_per_second == int(last["clock_ticks_per_second"]),
              "Monitor CPU counter frequency changed")
        if 0 <= left <= right:
            interval_start, interval_end = clock(first), clock(last)
            elapsed = interval_end - interval_start
            used = (right - left) * 1e9 / ticks_per_second
            cpu.append(used / elapsed)
            sampled_ns += elapsed
            cpu_ns += used
            counted_frames += bisect_left(finishes, interval_end) - bisect_left(finishes, interval_start)
    check(sampled_ns > 0, "No complete monitor CPU counter intervals")
    rss = [int(sample["rss_sum_kib"]) for sample in measured]
    per_minute = grouped((dict(sample, minute=(clock(sample) - start) // MINUTE_NS) for sample in measured), "minute")
    io_bytes = {}
    for key in ("read_bytes", "write_bytes"):
        first, last = (int(sample[key]) for sample in (measured[0], measured[-1]))
        io_bytes[key] = last - first if 0 <= first <= last else None
    return dict(
        total_samples=len(samples), measured_samples=len(measured),
        cpu_sampled_seconds=sampled_ns / 1e9, cpu_avg_cores=cpu_ns / sampled_ns,
        cpu_interval_cores=percentiles(cpu),
        cpu_ms_per_estimate=cpu_ns / 1e6 / counted_frames if counted_frames else None,
        cpu_counted_estimates=counted_frames, process_io_counter_delta_bytes=io_bytes,
        rss_first_mib=rss[0] / 1024, rss_last_mib=rss[-1] / 1024,
        rss_process_tree_mib=percentiles(rss, 1024),
        all_samples_peak_rss_mib=max(int(sample["rss_sum_kib"]) for sample in samples) / 1024,
        min_available_mib=min(int(sample["mem_available_kib"]) for sample in measured) / 1024,
        available_swap_mib=percentiles((int(sample["swap_free_kib"]) for sample in measured), 1024),
        temperature_c=percentiles((int(sample["temp_milli_c"]) for sample in measured), 1000),
        arm_clock_mhz=percentiles((int(sample["arm_clock_hz"]) for sample in measured), 1e6),
        throttle_codes=sorted({sample["throttled"] for sample in measured}),
        active_throttle_samples=sum(bool(int(sample["throttled"].split("=")[1], 16) & 0xFFFF)
                                    for sample in measured),
        startup_peak_rss_mib=max((int(sample["rss_sum_kib"]) / 1024 for sample in samples
                                  if clock(sample) < start), default=None),
        rss_mib_each_minute=[{
            "minute": minute, "median": percentiles((int(sample["rss_sum_kib"]) for sample in samples), 1024)["p50"],
            "peak": max(int(sample["rss_sum_kib"]) for sample in samples) / 1024,
        } for minute, samples in sorted(per_minute.items())],
    )


def stopped_trial(run, status, expected_ticks):
    check(status.startswith("exit_status=") and status != "exit_status=0", "Expected stopped trial status")
    frames = optional_json_lines(run / "frames.jsonl") or []
    measured = [row for row in frames if row.get("status") == "ok" and not row["warmup"]]
    check(all(a["frame"] < b["frame"] and a["finish_ns"] < b["finish_ns"] for a, b in pairwise(measured)),
          "Stopped trial's successful frames are out of order")
    slots = optional_json_lines(run / "opportunities.jsonl")
    scored_slots = [row for row in slots if row["epoch"] == "measured"] if slots is not None else None
    events = optional_json_lines(run / "admission_events.jsonl")
    radio_returns = [row for row in events or [] if row["epoch"] == "measured" and row["event"] == "capture_return"]
    returned = grouped(radio_returns, "capture_id")
    hashes = [event["iq_sha256"] for event in radio_returns]
    check(len(hashes) == len(set(hashes)) and all(SHA256.fullmatch(digest) for digest in hashes),
          "Repeated or invalid IQ digests in stopped trial")
    lifecycle = optional_json_lines(run / "lifecycle.jsonl") or []
    updates = grouped((row for row in lifecycle if row["event"] == "pf_update"), "capture_id")
    read_begins = grouped((row for row in lifecycle if row["event"] == "read_begin"), "capture_id")
    read_ends = grouped((row for row in lifecycle if row["event"] == "read_end"), "capture_id")
    observed_updates = 0
    observed_distinct_pairs = 0
    ages = []
    for row in measured:
        capture_id = row["capture_id"]
        matching = updates[capture_id]
        if matching:
            check(len(matching) == 1 and matching[0]["frame"] == row["frame"]
                  and row["checks_done_ns"] <= matching[0]["at_ns"] <= row["finish_ns"],
                  f"{row['capture_id']}: mismatched PF update before stop")
            observed_updates += 1
        returns = returned[capture_id]
        if len(returns) == 2:
            by_radio = {item["receiver"]: item for item in returns}
            check(set(by_radio) == {0, 1} and all(
                all(radio[key] == by_radio[index][key] for key in (
                    "iq_sha256", "refill_ns", "transport_iq_bytes", "complex64_bytes",
                )) and radio["transport_iq_bytes"] == IQ_BYTES and radio["complex64_bytes"] == 2 * IQ_BYTES
                for index, radio in enumerate(row["radios"])
            ), f"{capture_id}: mismatched receiver completion before stop")
            observed_distinct_pairs += 1
        begins = {item["receiver"]: item["at_ns"] for item in read_begins[capture_id]}
        ends = {item["receiver"]: item for item in read_ends[capture_id]}
        if len(read_begins[capture_id]) == len(read_ends[capture_id]) == 2 and set(begins) == set(ends) == {0, 1}:
            check(all(radio["start_ns"] <= begins[index] < ends[index]["at_ns"] == radio["native_refill_ns"]
                      and ends[index]["status"] == "ok" and ends[index]["bytes_returned"] == IQ_BYTES
                      for index, radio in enumerate(row["radios"])), f"{capture_id}: mismatched read interval before stop")
            ages.append(dma_age_ns(row, {capture_id: [(begins[index], ends[index]["at_ns"]) for index in (0, 1)]}))
    if scored_slots:
        ids = {row["capture_id"] for row in scored_slots if row["outcome"] == "admitted"}
        check(all(row["capture_id"] in ids for row in measured), "Stopped trial has output without admission")
    process_releases = {row["capture_id"] for row in events or []
                        if row["event"] == "processing_done" and row["epoch"] == "measured"}
    monitor = run.with_name(run.name + ".monitor.tsv")
    with monitor.open() as stream:
        samples = list(csv.DictReader(stream, delimiter="\t"))
    host_stats = None
    observed_scored_seconds = None
    if measured and len(samples) >= 2:
        began = measured[0]["due_ns"] - measured[0]["admission_tick"] * PERIOD_NS
        stopped = int(samples[-1]["monotonic_ns"]) + 1
        if sum(began <= int(sample["monotonic_ns"]) < stopped for sample in samples) >= 2:
            observed_scored_seconds = (stopped - 1 - began) / 1e9
            host_stats = monitor_stats(monitor, began, stopped, measured)
    with run.with_name(run.name + ".log").open() as log:
        stop_messages = [line.strip() for line in log if line.startswith("Watchdog stopped benchmark:")]
    command_path = run.with_name(run.name + ".command.txt")
    record = "--record" in shlex.split(command_path.read_text()) if command_path.exists() else None
    latencies = [row["finish_ns"] - row["due_ns"] for row in measured]
    finishes = [row["finish_ns"] for row in measured]
    return dict(
        trial=run.name, exit_status=int(status.split("=")[1]), evidence_verified=False,
        full_4hz_30_minute_cadence=False, launched_with_recording=record,
        archive_present_in_evidence=(run / "iq.zarr").exists() or (run / "archive_hashes.json").exists(),
        watchdog_stop_reasons=stop_messages,
        observed_completed_warmup=sum(row.get("status") == "ok" and row["warmup"] for row in frames),
        expected_measured_ticks=expected_ticks, recorded_measured_opportunities=None if scored_slots is None else len(scored_slots),
        observed_scored_seconds_to_last_monitor=observed_scored_seconds,
        recorded_measured_outcomes=dict(sorted(Counter(row["outcome"] for row in scored_slots).items()))
        if scored_slots is not None else None,
        observed_completed_measured=len(measured), measured_started=bool(measured or scored_slots),
        observed_measured_forward_and_estimate=len(measured), matched_measured_pf_updates=observed_updates,
        measured_successes_with_distinct_paired_iq=observed_distinct_pairs,
        observed_measured_radio_return_calls=len(radio_returns),
        observed_measured_transport_iq_bytes=sum(event["transport_iq_bytes"] for event in radio_returns),
        matched_measured_processing_releases=len(process_releases.intersection(row["capture_id"] for row in measured)),
        last_observed_measured_tick=measured[-1]["admission_tick"] if measured else None,
        observed_tick_to_bearing_ms=percentiles(latencies, 1e6),
        observed_output_gap_ms=percentiles((b - a for a, b in pairwise(finishes)), 1e6),
        observed_estimates_over_250ms=sum(latency > PERIOD_NS for latency in latencies),
        observed_estimates_over_500ms=sum(latency > 2 * PERIOD_NS for latency in latencies),
        matched_measured_dma_ages=len(ages),
        observed_older_receiver_dma_age_at_bearing_ms={
            "lower_bound": percentiles((lower for lower, _ in ages), 1e6),
            "upper_bound": percentiles((upper for _, upper in ages), 1e6),
        } if ages else None,
        frame_errors=[dict(frame=row["frame"], **{key: row.get(key) for key in ("stage", "error")})
                      for row in frames if row.get("status") == "error"],
        monitor_samples=len(samples),
        max_sampled_process_tree_rss_mib=max((int(row["rss_sum_kib"]) / 1024 for row in samples), default=None),
        min_sampled_mem_available_mib=min((int(row["mem_available_kib"]) / 1024 for row in samples), default=None),
        post_warmup_monitor=host_stats,
    )


def verify_trial(run, ticks, warmup, record, require_release):
    status = run.with_name(run.name + ".status.txt").read_text().strip()
    check(status == "exit_status=0", f"Trial exit status: {status}")
    frames = json_lines(run / "frames.jsonl")
    opportunities = json_lines(run / "opportunities.jsonl")
    events = json_lines(run / "admission_events.jsonl")
    windows = json.loads((run / "windows.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    radios = json.loads((run / "radio_after.json").read_text())
    check(len(radios) == 2 and all(not entry.get("error") and not entry["mismatches"] for entry in radios)
          and summary["radio_readback_verified"], "Static postflight radio check failed")
    serials = [entry["identity"]["serial"] for entry in radios]
    check(len(set(serials)) == 2, "The two radio serials are identical")
    trial = summary.get("oneblock_trial")
    captures = verify_windows(windows, opportunities, events, frames, ticks, warmup, serials, trial)
    completed = frames[warmup:]
    check(summary["counts"] == dict(warmup=warmup, completed=len(completed), error=0)
          and summary["forwards"] == summary["pf"]["trajectory_steps"] == len(frames)
          and summary["nice"] == 19, "Summary counts or runner priority differ from evidence")
    archive = verify_archive(run, frames, summary, record, ticks + warmup)
    check(not require_release or trial is not None, "Expected a one-block lifecycle")
    owned, updates, read_windows = verify_lifecycle(run, captures, events, frames, trial) if trial else ({}, {}, {})
    start, end, drain = (windows[-1][key] for key in ("start_ns", "end_ns", "drained_ns"))
    measured = [row for row in opportunities if row["epoch"] == "measured"]
    outcomes = Counter(row["outcome"] for row in measured)
    accepted = [row for row in measured if row["outcome"] == "admitted"]
    ready_times = [captures[row["capture_id"]][0] for row in accepted]
    finish = [row["finish_ns"] for row in completed]
    latencies = [row["finish_ns"] - row["due_ns"] for row in completed]
    finish_gaps = [b - a for a, b in pairwise(finish)]
    late_starts = sum(any(at >= row["expires_ns"] for at in captures[row["capture_id"]][2]) for row in accepted)
    summary_of = lambda values: percentiles(values, 1e6)
    bins = grouped((dict(row, minute=(row["due_ns"] - start) // MINUTE_NS) for row in measured), "minute")
    rows_by_id = {row["capture_id"]: row for row in completed}
    ages = [dma_age_ns(row, read_windows) for row in completed] if trial else []
    stall_age = []
    for stall_start, stall_end in trial["stalls"] if trial else []:
        resumed = next((slot for slot in accepted if slot["tick"] >= stall_end), None)
        row = rows_by_id.get(resumed["capture_id"]) if resumed else None
        lower, upper = (age / 1e6 for age in dma_age_ns(row, read_windows)) if row else (None, None)
        stall_age.append(dict(first_withheld_tick=stall_start, resumed_opportunity_tick=stall_end,
                              first_admitted_capture_id=resumed["capture_id"] if resumed else None,
                              older_receiver_dma_age_at_bearing_lower_ms=lower,
                              older_receiver_dma_age_at_bearing_upper_ms=upper))
    credit_skips = Counter(
        row.get("downstream_head_state") or "no_downstream_head" for row in measured if row["outcome"] == "downstream_full"
    )
    minute_stats = []
    for minute, slots in sorted(bins.items()):
        bearings = [rows_by_id[row["capture_id"]]["finish_ns"] - row["due_ns"]
                    for row in slots if row["capture_id"] in rows_by_id]
        minute_stats.append(dict(minute=minute, opportunities=len(slots), bearing_count=len(bearings),
                                 outcomes=dict(sorted(Counter(row["outcome"] for row in slots).items())),
                                 tick_to_bearing_ms=summary_of(bearings)))
    return dict(
        trial=run.name, warmup_frames=warmup, measured_seconds=(end - start) / 1e9,
        downstream_capacity=trial["downstream_capacity"] if trial else None,
        snapshot_mode=trial["snapshot_mode"] if trial else None,
        runtime_settings={key: summary[key] for key in ("nice", "cpu_affinity", "torch_threads", "numba_threads")},
        offered=ticks, admitted=outcomes["admitted"], outcomes=dict(sorted(outcomes.items())),
        downstream_full_by_head_state=dict(sorted(credit_skips.items())),
        expired_after_capture=len(accepted) - len(completed),
        receiver_calls=[len(accepted)] * 2, unique_radio_iq_arrays=2 * len(accepted),
        receive_starts_after_their_tick=late_starts,
        transport_iq_bytes=2 * len(accepted) * IQ_BYTES,
        distinct_pairs_with_forward_and_pf_estimate=len(completed), errors=0,
        measured_observed_pf_updates=len(updates) - warmup if trial else None,
        output_hz_per_window=len(completed) * 1e9 / (end - start),
        output_hz_between_first_and_last=(len(finish) - 1) * 1e9 / (finish[-1] - finish[0]) if len(finish) > 1 else None,
        last_processing_release_ms_from_window_end=(captures[completed[-1]["capture_id"]][1] - end) / 1e6
        if completed else None,
        window_drain_ms=(drain - end) / 1e6, estimates_at_or_after_window_end=sum(at >= end for at in finish),
        full_4hz_30_minute_cadence=(ticks == 7200 == outcomes["admitted"] == len(completed) and not late_starts),
        estimates_over_250ms=sum(latency > PERIOD_NS for latency in latencies),
        estimates_over_500ms=sum(latency > 2 * PERIOD_NS for latency in latencies),
        output_gaps_over_250ms=sum(gap > PERIOD_NS for gap in finish_gaps),
        tick_to_bearing_ms=summary_of(latencies), output_gap_ms=summary_of(finish_gaps),
        tick_to_snapshots_ready_ms=summary_of(ready - row["due_ns"] for row, ready in zip(accepted, ready_times, strict=True)),
        tick_to_owned_iq_ms=summary_of(owned[row["capture_id"]] - row["due_ns"]
                                        for row in accepted if row["capture_id"] in owned),
        owned_iq_to_snapshots_ready_ms=summary_of(ready - owned[row["capture_id"]]
                                                   for row, ready in zip(accepted, ready_times, strict=True)
                                                   if row["capture_id"] in owned),
        snapshots_ready_to_claim_ms=summary_of(row["claim_ns"] - row["capture_ready_ns"] for row in completed),
        older_receiver_dma_age_at_bearing_ms={
            "lower_bound": summary_of(lower for lower, _ in ages),
            "upper_bound": summary_of(upper for _, upper in ages),
        } if trial else None,
        deliberate_stall_resumption_age_bounds=stall_age,
        claim_to_bearing_ms=summary_of(row["finish_ns"] - row["claim_ns"] for row in completed),
        claim_to_processing_release_ms=summary_of(captures[row["capture_id"]][1] - row["claim_ns"] for row in completed),
        dispatch_to_processing_release_ms=summary_of(captures[row["capture_id"]][1] - row["dispatch_ns"] for row in completed),
        render_start_to_features_ready_ms=summary_of(row["pair_ready_ns"] - row["render_start_ns"] for row in completed),
        forward_ms=summary_of(row["forward_done_ns"] - row["nn_start_ns"] for row in completed),
        pf_update_estimate_ms=summary_of(row["finish_ns"] - row["checks_done_ns"] for row in completed),
        by_minute=minute_stats,
        monitor=monitor_stats(run.with_name(run.name + ".monitor.tsv"), start, end, completed),
        archive=archive,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--ticks", type=int, required=True)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--require-acquisition-release", action="store_true")
    parser.add_argument("--stopped", action="store_true", help="Report partial progress for a nonzero exit")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.stopped:
        status = args.run.with_name(args.run.name + ".status.txt").read_text().strip()
        result = stopped_trial(args.run, status, args.ticks)
    else:
        result = verify_trial(args.run, args.ticks, args.warmup, args.record, args.require_acquisition_release)
    rendered = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(rendered, end="")
    else:
        args.out.write_text(rendered)


if __name__ == "__main__":
    main()
