"""Recompute admission, inference, and recording metrics from the Pi evidence."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from math import fsum, isfinite
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile

import yaml


JOB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JOB.parent / "pi_live_dual_usb/review"))
from verify_live import (  # noqa: E402
    EXPECTED_SHA256, RADIOS, SAMPLES, SHA256, file_hash, quantiles, read_json, read_tsv, require, sorted_equal, timings,
    verify_manifest, verify_monitor, verify_radio, verify_radio_rows,
)


PERIOD_NS = 250_000_000
READ_TIMEOUT_NS = 8_000_000_000
DRAIN_TIMEOUT_NS = 12_000_000_000
LOGICAL_IQ_BYTES_PER_RADIO = 2 * SAMPLES * 4
SERIALS = [radio[1] for radio in RADIOS]


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def verify_epoch(window, opportunities, events, frames, hashes):
    """Reconstruct the two credits and every receiver call from the event order."""
    epoch = window["epoch"]
    begin, end, drain = (window[key] for key in ("start_ns", "end_ns", "drained_ns"))
    require(0 < begin <= end <= window["clock_closed_ns"] <= drain < end + DRAIN_TIMEOUT_NS,
            f"{epoch} close and drain timeline")
    require(window["error"] is None and window["drain_ns"] == drain - end,
            f"{epoch} error or inconsistent drain")
    require(len(events) >= 2 and all(event["epoch"] == epoch for event in events)
            and events[-1]["event"] == "drained" and events[-1]["at_ns"] == drain
            and sorted_equal([event["at_ns"] for event in events]), f"{epoch} malformed event order")

    rows_by_id = {row["capture_id"]: row for row in frames}
    require(len(rows_by_id) == len(frames), f"{epoch} frame capture IDs repeat")
    counts = Counter()
    pending = pending_state = processing = None
    pairs = {}
    missed_receiver_start = 0
    after_window_receiver_start = 0
    for seq, event in enumerate(events):
        kind, at, capture_id = (event[key] for key in ("event", "at_ns", "capture_id"))
        require(event["seq"] == seq and begin <= at <= drain, f"{epoch} event sequence {seq}")
        if kind == "opportunity":
            tick = counts[kind]
            require(tick < len(opportunities), f"{epoch} unexpected opportunity event {tick}")
            opportunity = opportunities[tick]
            due = begin + tick * PERIOD_NS
            expected = "expired" if at >= due + PERIOD_NS else "busy" if pending else "admitted"
            require(opportunity == dict(
                epoch=epoch, tick=tick, due_ns=due, expires_ns=due + PERIOD_NS, decision_ns=at,
                outcome=expected, capture_id=f"{epoch}:{tick}" if expected == "admitted" else None,
                pending_capture_id=pending, pending_state=pending_state, processing_capture_id=processing,
            ) and at >= due and event["tick"] == tick and event["outcome"] == expected
               and capture_id == opportunity["capture_id"], f"{epoch} invalid opportunity {tick}")
            counts[expected] += 1
            if expected == "admitted":
                require(at < end and counts["window_closed"] == 0, f"{epoch} capture reserved at or after close")
                pending, pending_state = capture_id, "reserved"
                pairs[capture_id] = dict(opportunity=opportunity, calls={}, returns={})
            elif expected == "busy":
                counts[f"busy_{pending_state}"] += 1
        elif kind == "capture_call":
            require(capture_id in pairs and pending == capture_id and pending_state in ("reserved", "capturing"),
                    f"{epoch} receiver call for a skipped or unreserved pair {capture_id}")
            pair, ridx = pairs[capture_id], event["receiver"]
            require(ridx in (0, 1) and event["serial"] == SERIALS[ridx] and ridx not in pair["calls"],
                    f"{capture_id} wrong or duplicate receiver call")
            pair["calls"][ridx] = at
            pending_state = "capturing"
        elif kind == "capture_return":
            require(pending == capture_id and pending_state == "capturing", f"{capture_id} return without capture")
            pair, ridx = pairs[capture_id], event["receiver"]
            require(ridx in pair["calls"] and ridx not in pair["returns"], f"{capture_id} unpaired receiver return")
            radio_start, refill = (event[key] for key in ("receiver_start_ns", "refill_ns"))
            require(pair["calls"][ridx] <= radio_start < refill <= at, f"{capture_id} receiver timing")
            missed_receiver_start += radio_start >= pair["opportunity"]["expires_ns"]
            after_window_receiver_start += epoch == "measured" and radio_start >= end
            iq_hash = event["iq_sha256"]
            require(SHA256.fullmatch(iq_hash) and iq_hash not in hashes
                    and event["transport_iq_bytes"] == LOGICAL_IQ_BYTES_PER_RADIO
                    and event["complex64_bytes"] == 2 * LOGICAL_IQ_BYTES_PER_RADIO,
                    f"{capture_id} duplicate or malformed capture IQ")
            hashes.add(iq_hash)
            pair["returns"][ridx] = event
        elif kind == "pair_ready":
            require(pending == capture_id and pending_state == "capturing", f"{capture_id} duplicate pending pair")
            pair = pairs[capture_id]
            require(len(pair["returns"]) == 2 and at < pair["opportunity"]["decision_ns"] + READ_TIMEOUT_NS,
                    f"{capture_id} incomplete or timed-out pair became ready")
            pair["ready_ns"] = at
            pending_state = "ready"
        elif kind in ("claim", "ready_expired"):
            require(pending == capture_id and pending_state == "ready" and processing is None,
                    f"{capture_id} invalid pending-to-processing boundary")
            pair = pairs[capture_id]
            ready_wait = at - pair["ready_ns"]
            require((kind == "ready_expired") == (epoch == "measured" and ready_wait >= PERIOD_NS),
                    f"{capture_id} incorrect ready-pair expiry")
            if kind == "ready_expired":
                require(event["capture_ready_ns"] == pair["ready_ns"] and event["ready_wait_ns"] == ready_wait
                        and capture_id not in rows_by_id, f"{capture_id} stale capture reached pipeline")
                pair["expired"] = True
            else:
                require(capture_id in rows_by_id, f"{capture_id} claimed capture lacks a frame")
                row = rows_by_id[capture_id]
                require(row["frame"] == event["frame"] and row["claim_ns"] == at
                        and row["capture_ready_ns"] == pair["ready_ns"]
                        and row["dispatch_ns"] == pair["opportunity"]["decision_ns"]
                        and row["admission_tick"] == row["slot"] == pair["opportunity"]["tick"]
                        and row["due_ns"] == pair["opportunity"]["due_ns"], f"{capture_id} frame lineage")
                for ridx, radio in enumerate(row["radios"]):
                    returned = pair["returns"][ridx]
                    require(returned["receiver_start_ns"] == radio["start_ns"]
                            and returned["at_ns"] >= radio["snapshot_ns"]
                            and all(returned[key] == radio[key] for key in (
                                "refill_ns", "iq_sha256", "complex64_bytes", "transport_iq_bytes",
                            )), f"{capture_id} radio {ridx} frame lineage")
                require(row["claim_ns"] <= row["render_start_ns"], f"{capture_id} render before ownership")
                processing = capture_id
            pending = pending_state = None
        elif kind == "processing_done":
            require(processing == capture_id, f"{capture_id} released unowned processing credit")
            row = rows_by_id[capture_id]
            require(event["frame"] == row["frame"] and max(row["finish_ns"], row["archive_done_ns"]) <= at,
                    f"{capture_id} released processing before PF or both writers finished")
            pairs[capture_id]["released_ns"] = at
            processing = None
        elif kind == "window_closed":
            require(capture_id is None and counts["opportunity"] == len(opportunities)
                    and event["window_end_ns"] == end and at == window["clock_closed_ns"], f"{epoch} invalid close")
        elif kind == "drained":
            require(capture_id is None and counts["window_closed"] == 1 and pending is None and processing is None,
                    f"{epoch} drained with outstanding work")
        else:
            raise RuntimeError(f"{epoch} unexpected event {kind}")
        require((event["pending_capture_id"], event["pending_state"], event["processing_capture_id"])
                == (pending, pending_state, processing), f"{epoch} ownership diverged at event {seq}")
        counts[kind] += 1

    observed = dict(admitted=counts["admitted"], busy=counts["busy"], expired=counts["expired"],
                    expired_ready=counts["ready_expired"], claimed=counts["claim"],
                    completed=counts["processing_done"], opportunity_count=counts["opportunity"],
                    receiver_calls=[counts["admitted"], counts["admitted"]],
                    pending_capture_id=None, pending_state=None, processing_capture_id=None)
    require(all(window[key] == value for key, value in observed.items())
            and counts["admitted"] == len(frames) + counts["ready_expired"]
            and counts["opportunity"] == len(opportunities)
            and counts["claim"] == counts["processing_done"] == len(frames)
            and counts["drained"] == 1 and counts["window_closed"] == 1,
            f"{epoch} mismatch between logged opportunities, clear credits, and complete frame evidence")
    require(after_window_receiver_start == 0, f"{epoch} actual receiver start after scored window")
    observed["busy_by_pending_state"] = {state: counts[f"busy_{state}"] for state in ("reserved", "capturing", "ready")}
    return pairs, observed, missed_receiver_start


def verify_frames(rows, warmup, run):
    prior = None
    seen = set()
    for index, row in enumerate(rows):
        label = f"{run} frame {index}"
        require(row["frame"] == index and row["status"] == "ok" and row["warmup"] is (index < warmup)
                and row["epoch"] == ("warmup" if index < warmup else "measured"), f"{label} invalid index or status")
        moments = [row[key] for key in (
            "due_ns", "dispatch_ns", "capture_ready_ns", "claim_ns", "render_start_ns", "pair_ready_ns",
            "wrapper_start_ns", "nn_start_ns", "forward_done_ns", "wrapper_done_ns",
            "archive_join_start_ns", "checks_done_ns", "finish_ns",
        )]
        require(sorted_equal(moments) and row["forward_done_ns"] > row["nn_start_ns"], f"{label} stage timing")
        pubs, writers = row["render_publish_ns_by_radio"], row["archive_done_ns_by_radio"]
        require(len(pubs) == len(writers) == 2 and row["pair_ready_checks"] > 0
                and row["archive_done_ns"] == max(writers), f"{label} missing feature publication or writer")
        for published, done in zip(pubs, writers, strict=True):
            require(row["render_start_ns"] <= published <= row["pair_ready_ns"]
                    and published <= done <= row["checks_done_ns"], f"{label} writer timing")
        verify_radio_rows(row, prior, seen, label)
        for key in ("single_likelihoods", "paired_likelihoods"):
            verify_likelihoods(row[key], label)
        for key in ("mean", "variance"):
            require(len(row[key]) == 2 and all(map(isfinite, row[key])), f"{label} invalid PF {key}")
        prior = row


def verify_likelihoods(heads, label):
    require(len(heads) == 2 and all(len(head) == 65 and all(isfinite(v) and v >= 0 for v in head)
            and abs(fsum(head) - 1) <= 1.1e-5 for head in heads), f"{label} invalid likelihoods")


def verify_archives(run, summary, rows, capacity, record):
    path = run / "archive_hashes.json"
    require(summary["recorded_and_verified"] is record, f"{run.name} wrong recording arm")
    if not record:
        require(not path.exists() and not (run / "iq.zarr").exists() and "archive" not in summary,
                f"{run.name} recording-off archive present")
        return None
    expected = [dict(frame=row["frame"], capture_id=row["capture_id"], receiver=ridx, sha256=radio["iq_sha256"])
                for row in rows for ridx, radio in enumerate(row["radios"])]
    require(read_json(path) == expected, f"{run.name} reopened IQ hashes differ from captured rows")
    archive = summary["archive"]
    require(archive["written_frames"] == list(range(len(rows))) and archive["capacity_per_receiver"] == capacity
            and archive["unwritten_tail_timestamp_fill_verified"] and archive["allocated_bytes"] > 0
            and archive["verified_iq_arrays"] == summary["verified_recorded_iq_arrays"] == len(expected)
            and len(archive["geometry"]) == 2, f"{run.name} incorrect archive allocation, coverage, or row selection")
    for geometry in archive["geometry"]:
        require(geometry["shape"] == [capacity, 2, SAMPLES] and geometry["dtype"] == "<c8"
                and geometry["chunks"] == [1, 2, SAMPLES // 2]
                and geometry["compressor"] == dict(id="blosc", cname="zstd", clevel=1, shuffle=2, blocksize=0),
                f"{run.name} unexpected archive geometry or codec")
    return archive


def verify_settings(run, summary, ticks, warmup, nframes, audit):
    expected = dict(nice=19, cpu_affinity=[0, 1, 2, 3], numba_threads=2, torch_threads=4,
                    torch_interop_threads=1, pending_capacity=1, processing_capacity=1, overlap_archive=True,
                    capture_timeout_ns=READ_TIMEOUT_NS, drain_timeout_ns=DRAIN_TIMEOUT_NS,
                    measured_max_ready_wait_ns=PERIOD_NS, samples_per_channel=SAMPLES,
                    radio_readback_verified=True, audit_features=audit, forwards=nframes)
    require(all(summary[key] == value for key, value in expected.items()), f"{run.name} runner settings")
    pf = summary["pf"]
    require(pf["particles"] == 32_768 and pf["seed"] == 0 and pf["noise_std"] == [0.075, 0.001]
            and pf["dt_per_accepted_observation"] == 1 and pf["trajectory_steps"] == nframes,
            f"{run.name} PF state or steps")
    require(all(summary["verified_input_sha256"][key] == value for key, value in EXPECTED_SHA256.items())
            and summary["resolved_spf_init"].endswith("/2026_11_29_dsp_promotion/promoted/spf/__init__.py"),
            f"{run.name} substituted source or weights")
    queue = summary["queue"]
    require(queue["transport"] == "thread" and queue["implementation"] == "queue.Queue"
            and queue["queue_owner_pid"] == queue["process_id"], f"{run.name} unexpected queue transport")
    config = yaml.safe_load((run / "live_capture.yaml").read_text())
    require(config["n-records-per-receiver"] == ticks + warmup and config["seconds-per-sample"] == 0.25
            and config["benchmark-heading-deg"] == 0 and not config["collector"]["kernel-buffer-count-programmed"],
            f"{run.name} unexpected generated YAML")
    for index, radio in enumerate(read_json(run / "radio_before.json")):
        receiver = config["receivers"][index]
        state, identity = radio["state"], radio["identity"]
        expected_receiver = {"receiver-uri": f"pluto://{identity['uri']}", "hardware-serial": identity["serial"],
                             "firmware-version": identity["firmware"], "f-carrier": int(state["lo"]),
                             "f-sampling": int(state["sample_rate"]), "bandwidth": int(state["bandwidth"]),
                             "rx-transport": "iio", "nelements": 2, "buffer-size": SAMPLES,
                             "antenna-spacing-m": 0.043, "theta-in-pis": (0, 0.5)[index]}
        require(all(receiver[key] == value for key, value in expected_receiver.items()),
                f"{run.name} stale receiver metadata")


def recompute_metrics(window, rows, pairs):
    duration_s = (window["end_ns"] - window["start_ns"]) / 1e9
    finish = [row["finish_ns"] for row in rows]
    metrics = defaultdict(list)
    for row in rows:
        pair = pairs[row["capture_id"]]
        for key, value in timings(row).items():
            metrics[key].append(value / 1e6)
        metrics["ready_wait"].append((row["claim_ns"] - row["capture_ready_ns"]) / 1e6)
        metrics["processing"].append((pair["released_ns"] - row["claim_ns"]) / 1e6)
    return {
        "timing_ms": {key: quantiles(values) for key, values in metrics.items()},
        "accepted_hz": window["admitted"] / duration_s,
        "completed_per_window_second": len(rows) / duration_s,
        "estimate_cadence_hz": (len(finish) - 1) * 1e9 / (finish[-1] - finish[0]) if len(finish) > 1 else None,
        "within_250ms": sum(row["finish_ns"] - row["due_ns"] <= PERIOD_NS for row in rows),
        "within_500ms": sum(row["finish_ns"] - row["due_ns"] <= 2 * PERIOD_NS for row in rows),
        "estimate_gaps_over_250ms": sum(b - a > PERIOD_NS for a, b in zip(finish, finish[1:])),
        "finished_after_window": sum(at >= window["end_ns"] for at in finish),
        "acquisition_longer_than_processing": sum(acq > process for acq, process in zip(
            metrics["acquisition"], metrics["processing"], strict=True)),
        "logical_iq_bytes": sum(event["transport_iq_bytes"] for pair in pairs.values()
                                for event in pair["returns"].values()),
        "drain_ms": window["drain_ns"] / 1e6,
    }


def verify_run(run, mode, ticks, warmup, radio_state=None, *, audit=False, known_iq=None):
    require(run.with_suffix(".status.txt").read_text().strip() == "exit_status=0", f"{run.name} process failure")
    verify_radio(run, radio_state, captured=True)
    summary = read_json(run / "summary.json")
    rows = read_jsonl(run / "frames.jsonl")
    windows = read_json(run / "windows.json")
    opportunities = read_jsonl(run / "opportunities.jsonl")
    events = read_jsonl(run / "admission_events.jsonl")
    require([window["epoch"] for window in windows] == (["warmup"] if warmup else []) + ["measured"],
            f"{run.name} epoch order")
    measured = windows[-1]
    require(measured == summary["measured_window"] and measured["end_ns"] - measured["start_ns"] == ticks * PERIOD_NS,
            f"{run.name} scored window length")
    if warmup:
        require(windows[0]["drained_ns"] <= measured["start_ns"]
                and windows[0]["admitted"] == windows[0]["completed"] == warmup, f"{run.name} warmup epoch")
    require(all(row["epoch"] in {window["epoch"] for window in windows} for row in opportunities + events),
            f"{run.name} unexpected evidence epoch")
    verify_settings(run, summary, ticks, warmup, len(rows), audit)
    verify_frames(rows, warmup, run.name)
    hashes = set() if known_iq is None else known_iq
    late_starts = 0
    for window in windows:
        epoch = window["epoch"]
        epoch_rows = [row for row in rows if row["epoch"] == epoch]
        pairs, observed, late = verify_epoch(window, [row for row in opportunities if row["epoch"] == epoch],
                                             [event for event in events if event["epoch"] == epoch], epoch_rows, hashes)
        late_starts += late
    require(observed["opportunity_count"] == ticks and len(rows) == observed["completed"] + warmup
            and summary["counts"] == dict(warmup=warmup, completed=observed["completed"], error=0),
            f"{run.name} wrong measured tick or output count")
    result = recompute_metrics(measured, epoch_rows, pairs)
    require(result["accepted_hz"] == summary["accepted_captures_per_window_second"]
            and result["logical_iq_bytes"] == summary["estimated_transport_iq_bytes"]
            and result["within_250ms"] == summary["deadline_met"]
            and result["finished_after_window"] == summary["estimates_after_window"], f"{run.name} summary discrepancy")
    return {**result, "window": observed, "worker_starts_after_tick_deadline_including_warmup": late_starts,
            "archive": verify_archives(run, summary, rows, ticks + warmup, mode == "on"),
            "peak_rss_kib": summary["peak_rss_kib"],
            "host": verify_monitor(run, measured["start_ns"], measured["drained_ns"])}


def verify_preservation(job, radio_state, full_evidence):
    results, raw = job / "results", job / "raw"
    verify_radio(results / "postflight", radio_state)
    radio = read_json(results / "radio_preservation.json")
    require(radio["identities_match"] and radio["observed_rf_state_matches"], "Observed radio readbacks changed")
    evidence = "remote_evidence" if full_evidence else "published_evidence"
    counts = {name: verify_manifest(raw / f"{name}.sha256", job) for name in (evidence, "runner")}
    result = {"observed_radio_state_matches": True, "sha256_checks": counts}
    if full_evidence:
        before, after = (read_json(results / f"preservation_{phase}.json") for phase in ("before", "after"))
        require(after.pop("matches_before") and after.pop("mismatches") == [] and before == after,
                "Pi preservation fingerprints changed across the suite")
        result["pi_fingerprints_match"] = True
    return result


def verify_replay(job):
    results = job / "results"
    live = results / "byte_audit_on"
    live_rows = read_jsonl(live / "frames.jsonl")
    nrows = len(live_rows)
    live_inputs = {"input/capture.yaml": file_hash(live / "live_capture.yaml"),
                   "model/config.yml": EXPECTED_SHA256["config.yml"],
                   "model/checkpoint_e1_s100000.pth": EXPECTED_SHA256["checkpoint_e1_s100000.pth"]}
    replay = {}
    for arm in ("baseline", "promoted"):
        run = results / f"archived_live_{arm}"
        require(run.with_suffix(".status.txt").read_text().strip() == "exit_status=0", f"{arm} replay failed")
        summary = read_json(run / "summary.json")
        require(summary["resolved_spf_init"].endswith(f"/2026_11_29_dsp_promotion/{arm}/spf/__init__.py")
                and summary["radio_contexts_opened"] == 0 and summary["audit_features"] and summary["forwards"] == nrows
                and not summary["live_acquisition_included"] and not summary["recorded_and_verified"]
                and summary["verified_input_sha256"] == live_inputs, f"Wrong {arm} replay workload")
        frames = read_jsonl(run / "frames.jsonl")
        for index, (actual, expected) in enumerate(zip(frames, live_rows, strict=True)):
            require(actual["frame"] == index and actual["warmup"] == expected["warmup"] and actual["status"] == "ok",
                    f"{arm} replay index {index} differs")
            for source, radio in zip(actual["radios"], expected["radios"], strict=True):
                require(source["source_index"] == index and source["iq_sha256"] == radio["iq_sha256"]
                        and source["source_timestamp_s"] == radio["capture_unix_s"], f"{arm} replay source differs")
        fields = read_json(run / "rendered_fields.json")
        require(len(fields) == 2 and all(len(receiver) == nrows and all(receiver) for receiver in fields),
                f"{arm} replay rendered field evidence is incomplete")
        with ZipFile(run / "craft_likelihoods.npz") as archive:
            craft = [archive.read(name) for name in ("single.npy", "paired.npy")]
        replay[arm] = dict(frames=frames, fields=fields, craft=craft, steering=summary["steering_sha256"])
    reference, promoted = replay["baseline"], replay["promoted"]
    require(all(reference[key] == promoted[key] for key in ("fields", "craft", "steering")),
            "Matching-IQ replay changed rendered fields, craft likelihoods, or steering")
    outputs = ("model_input_sha256", "model_output_sha256", "north_likelihood_sha256",
               "single_likelihoods", "paired_likelihoods", "mean", "variance")
    for actual, ref, original in zip(promoted["frames"], reference["frames"], live_rows, strict=True):
        require(all(actual[field] == ref[field] == original[field] for field in outputs),
                f"Matching-IQ model or PF output differs at frame {actual['frame']}")
        for first, second in zip(actual["radios"], ref["radios"], strict=True):
            require(all(first[key] and first[key] == second[key] for key in (
                "phase_sha256", "archived_phase_sha256", "source_metadata_sha256",
            )), f"Matching-IQ metadata differs at frame {actual['frame']}")
    proof = read_json(results / "archived_live_parity.json")
    require(proof["passed"] and proof["pairs"] == nrows and all(proof["exact"].values())
            and all(proof["capture_to_promoted_replay"].values()) and not proof["headline_timing"],
            "Pi matching-IQ parity did not pass")
    return {"matching_iq_pairs": nrows, "warmup": sum(row["warmup"] for row in live_rows),
            "rendered_fields_match": True, "live_and_replay_model_and_pf_match": True}


def verify_cold_attempts(job):
    results = {}
    for name in ("cold_byte_audit_first_attempt", "cold_byte_audit_retry_attempt"):
        run = job / "raw" / name / "byte_audit_off"
        windows = read_json(run / "windows.json")
        rows = read_jsonl(run / "frames.jsonl")
        require(run.with_suffix(".status.txt").read_text().strip() == "exit_status=1"
                and len(windows) == 1 and len(rows) == 1, f"{name} wrong cold-start failure evidence")
        window, row = windows[0], rows[0]
        require(window["epoch"] == "warmup" and window["admitted"] == 2 and window["completed"] == 1
                and window["drained_ns"] is None and "did not drain" in window["error"] and row["warmup"],
                f"{name} first launch reached scoring or failed outside warmup")
        results[name] = {"accepted_warmup_pairs": window["admitted"], "completed_warmup_pairs": window["completed"],
                         "render_to_features_ms": (row["pair_ready_ns"] - row["render_start_ns"]) / 1e6,
                         "first_estimate_after_warmup_close_ms": (row["finish_ns"] - window["end_ns"]) / 1e6}
    return results


def aggregate_mode(runs):
    def median_and_range(values):
        series = list(values)
        return {"median": median(series), "range": [min(series), max(series)]} if series else None

    timing = defaultdict(lambda: defaultdict(list))
    for run in runs:
        for metric, percentiles in run["timing_ms"].items():
            for percentile, value in percentiles.items():
                timing[metric][percentile].append(value)
    window_counts = ("opportunity_count", "admitted", "busy", "expired", "expired_ready", "completed")
    counters = ("within_250ms", "within_500ms", "estimate_gaps_over_250ms", "finished_after_window",
                "acquisition_longer_than_processing", "logical_iq_bytes", "worker_starts_after_tick_deadline_including_warmup")
    rates = ("accepted_hz", "completed_per_window_second", "estimate_cadence_hz", "drain_ms", "peak_rss_kib")
    return {
        "trials": len(runs),
        **{key: sum(run["window"][key] for run in runs) for key in window_counts},
        **{key: sum(run[key] for run in runs) for key in counters},
        **{key: median_and_range(run[key] for run in runs if run[key] is not None) for key in rates},
        "busy_by_pending_state": {state: sum(run["window"]["busy_by_pending_state"][state] for run in runs)
                                  for state in ("reserved", "capturing", "ready")},
        "timing_ms": {metric: {percentile: median_and_range(series) for percentile, series in scores.items()}
                      for metric, scores in timing.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=JOB)
    parser.add_argument("--full-evidence", action="store_true",
                        help="check the original private Pi fingerprints and full evidence manifest")
    args = parser.parse_args()
    output = {}
    order = read_tsv(args.job / "results/trial_order.tsv")
    names = [(f"trial_{repeat:02d}_{mode}", mode, "0") for repeat in range(1, 6) for mode in ("on", "off")]
    require([(row["name"], row["record"], row["exit_status"]) for row in order] == names,
            "timed trial order, run count, or exits disagree with the protocol")
    require(sorted_equal([datetime.fromisoformat(row[key]) for row in order for key in ("launched_utc", "completed_utc")]),
            "timing trials overlapped or launch timestamps are inconsistent")
    radio_state = verify_radio(args.job / "results/preflight")
    known_iq = set()
    for name, mode, _ in names:
        output[name] = verify_run(args.job / "results" / name, mode, ticks=128, warmup=8,
                                  radio_state=radio_state, known_iq=known_iq)
    for mode in ("on", "off"):
        name = f"byte_audit_{mode}"
        output[name] = verify_run(args.job / "results" / name, mode, ticks=16, warmup=8,
                                  radio_state=radio_state, audit=True, known_iq=known_iq)
    output["preservation"] = verify_preservation(args.job, radio_state, args.full_evidence)
    output["replay"] = verify_replay(args.job)
    output["cold_attempts"] = verify_cold_attempts(args.job)
    output["modes"] = {mode: aggregate_mode([output[name] for name, arm, _ in names if arm == mode])
                       for mode in ("on", "off")}
    output["unique_captured_iq_arrays_across_completed_launches"] = len(known_iq)
    print(json.dumps(output, indent=2, sort_keys=True))
