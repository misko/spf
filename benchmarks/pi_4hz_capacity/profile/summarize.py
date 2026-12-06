"""Verify and summarize the acquisition profile from a mirror of the Pi job."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


PROFILE = Path(__file__).resolve().parent
BASELINE = PROFILE.parents[1] / "pi_admission_4hz"
MIB = 1024 * 1024


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(path.read_text())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_trace(path, usbfs_paths):
    with path.open(newline="") as stream:
        events = list(csv.DictReader(stream, delimiter="\t"))
    require(events[0]["event"] == "start" and events[-1]["event"] == "end"
            and events[-1]["result"] == "0"
            and len({event["pid"] for event in events}) == 1, "USB trace has incomplete coverage")
    pending = {}
    per_device = defaultdict(list)
    for event in sorted(events[1:-1], key=lambda row: int(row["monotonic_ns"])):
        name = event["event"]
        path = event["usbfs_path"]
        require(path in usbfs_paths and event["result"] == "0" and event["urb_status"] == "0",
                "USB observer reports an unexpected device, error or URB status")
        require(name in {"submit", "reap", "reap_ndelay"}, f"Unexpected USB operation {name}")
        key = path, event["fd"], event["urb_pointer"]
        if name == "submit":
            require(key not in pending, "URB resubmitted before reap")
            pending[key] = event
            continue
        submit = pending.pop(key)
        require(all(submit[field] == event[field] for field in ("urb_type", "endpoint", "requested_length")),
                "USB submit and reap disagree")
        per_device[path].append({
            "submit": int(submit["monotonic_ns"]), "reap": int(event["monotonic_ns"]),
            "type": int(event["urb_type"]), "endpoint": int(event["endpoint"]),
            "requested": int(event["requested_length"]), "actual": int(event["actual_length"]),
            "submit_tid": int(submit["tid"]), "reap_tid": int(event["tid"]),
        })
    require(not pending and set(per_device) == set(usbfs_paths), "Incomplete USB URBs")
    return per_device


def time_stats(values):
    return dict(n=len(values), min_ms=round(min(values) / 1e6, 3),
                median_ms=round(median(values) / 1e6, 3), max_ms=round(max(values) / 1e6, 3))


def stats(samples):
    columns = defaultdict(list)
    for sample in samples:
        for name, value in sample.items():
            columns[name].append(value)
    return {name: time_stats(values) for name, values in columns.items()}


def baseline_timing(root, mode):
    samples = []
    trials = sorted((root / "results").glob(f"trial_*_{mode}"))
    for trial in trials:
        frames = read_jsonl(trial / "frames.jsonl")
        for frame in frames:
            if frame["epoch"] != "measured":
                continue
            radio = max(frame["radios"], key=lambda radio: radio["snapshot_ns"])
            samples.append(dict(
                pair_acquisition=frame["acquisition_ns"],
                pyadi_rx=radio["refill_ns"] - radio["start_ns"],
                metadata=radio["metadata_done_ns"] - radio["refill_ns"],
                destroy=radio["buffer_destroyed_ns"] - radio["metadata_done_ns"],
                legacy_buffer_and_validation=radio["prepared_ns"] - radio["buffer_destroyed_ns"],
                snapshot_and_phase=radio["snapshot_ns"] - radio["prepared_ns"],
            ))
    require(len(trials) == 5 and len(samples) == 320, "Incomplete uninstrumented baseline")
    return stats(samples)


def profile_capture(capture, frame_radio, transfers):
    require(capture["iq_sha256"] == frame_radio["iq_sha256"]
            and capture["receiver_start_ns"] == frame_radio["start_ns"],
            "Profile matched a different base-frame snapshot")
    marks = capture["marks"]
    spans = defaultdict(list)
    for name, begin, end, returned in capture["spans"]:
        require(all(a <= b for a, b in zip(begin, end, strict=True)), "Negative call duration")
        spans[name].append((begin, end, returned))
    require(Counter({name: len(calls) for name, calls in spans.items()}) == {
        "iio_create": 1, "iio_refill": 1, "iio_destroy": 1, "iio_channel_read": 4,
        "iio_channel_attr_read": 4, "python_channel_read": 4, "pyadi_init_channels": 1, "pyadi_buffered": 1,
    }, "Unexpected legacy acquisition call sequence")
    create, refill, destroy, init, buffered = (spans[name][0] for name in (
        "iio_create", "iio_refill", "iio_destroy", "pyadi_init_channels", "pyadi_buffered"))
    require(refill[2] == 4 * MIB and [row[2] for row in spans["iio_channel_read"]] == [MIB] * 4,
            "Unexpected native refill or channel read size")
    require(marks["receiver_enter"][0] <= buffered[0][0] <= init[0][0] <= create[0][0] <= create[1][0]
            <= init[1][0] <= refill[0][0] <= refill[1][0] <= buffered[1][0] <= marks["pyadi_rx_done"][0]
            <= marks["metadata_done"][0] <= destroy[0][0] <= destroy[1][0] <= marks["destroy_done"][0],
            "Unexpected create, refill, reconstruction, metadata or destroy order")
    require(all(marks["pyadi_rx_done"][0] <= start[0] <= end[0] <= marks["metadata_done"][0]
                for start, end, _ in spans["iio_channel_attr_read"]), "RSSI/gain bounds")
    require(all(refill[1][0] <= start[0] <= end[0] <= buffered[1][0]
                for start, end, _ in spans["python_channel_read"]), "Channel extraction bounds")
    require(all(python[0][0] <= native[0][0] <= native[1][0] <= python[1][0]
                for python, native in zip(spans["python_channel_read"], spans["iio_channel_read"], strict=True)),
            "Native channel read bounds")

    wall, cpu = {}, {}

    def add(name, intervals):
        wall[name] = sum(end[0] - start[0] for start, end in intervals)
        cpu[name] = sum(end[1] - start[1] for start, end in intervals)

    for name, a, b in (
        ("receiver_capture", "receiver_enter", "receiver_exit"),
        ("pyadi_rx", "receiver_enter", "pyadi_rx_done"),
        ("metadata", "pyadi_rx_done", "metadata_done"),
        ("destroy", "metadata_done", "destroy_done"),
        ("legacy_buffer_conversion_and_power", "destroy_done", "legacy_buffer_done"),
        ("validation", "legacy_buffer_done", "validation_done"),
        ("snapshot_and_phase", "validation_done", "snapshot_done"),
        ("iq_hash_and_return", "snapshot_done", "receiver_exit"),
    ):
        add(name, [(marks[a], marks[b])])
    for name, calls in spans.items():
        add(name, [(a, b) for a, b, _ in calls])
    add("buffer_lifecycle_create_and_destroy", [(create[0], create[1]), (destroy[0], destroy[1])])
    add("post_refill_extraction", [(refill[1], buffered[1])])
    add("pyadi_complex_reconstruction", [(buffered[1], marks["pyadi_rx_done"])])
    require(all(wall[name] >= 0 and cpu[name] >= 0 for name in wall),
            "Negative wall or thread CPU interval")

    in_call = [row for row in transfers
               if marks["receiver_enter"][0] <= row["submit"] <= row["reap"] <= marks["receiver_exit"][0]]
    iq = sorted((row for row in in_call if row["requested"] == MIB), key=lambda row: row["submit"])
    require(len(iq) == 4 and all(
        row["type"] == 3 and row["endpoint"] == 0x87 and row["actual"] == MIB
        and row["submit_tid"] == row["reap_tid"] == capture["tid"]
        and refill[0][0] <= row["submit"] < row["reap"] <= refill[1][0] for row in iq
    ) and all(left["reap"] < right["submit"] for left, right in zip(iq, iq[1:])),
            "Expected four serial 1 MiB payload URBs inside native refill")
    create_transfers, refill_transfers, destroy_transfers = (
        [row for row in in_call if start[0] <= row["submit"] <= row["reap"] <= end[0]]
        for start, end, _ in (create, refill, destroy)
    )
    require([(row["type"], row["endpoint"], row["actual"]) for row in create_transfers]
            == [(2, 0, 0), (3, 5, 34), (3, 0x87, 2), (3, 5, 14), (3, 0x87, 2)]
            and [(row["type"], row["endpoint"], row["actual"]) for row in destroy_transfers]
            == [(3, 5, 19), (3, 0x87, 2), (2, 0, 0)]
            and [(row["type"], row["endpoint"], row["actual"]) for row in refill_transfers[:3]]
            == [(3, 5, 29), (3, 0x87, 8), (3, 0x87, 9)],
            "Unexpected setup, refill-header or teardown USB chronology")
    first, last = iq[0]["submit"], iq[-1]["reap"]
    create_reply, refill_reply, final_control = create_transfers[2], refill_transfers[1], destroy_transfers[-1]
    usb = dict(
        create_first_bulk_reply_submit_to_reap=create_reply["reap"] - create_reply["submit"],
        refill_first_bulk_reply_submit_to_reap=refill_reply["reap"] - refill_reply["submit"],
        destroy_final_control_submit_to_reap=final_control["reap"] - final_control["submit"],
        receiver_enter_to_first_payload_submit=first - marks["receiver_enter"][0],
        refill_enter_to_first_payload_submit=first - refill[0][0],
        first_payload_submit_to_last_reap=last - first,
        last_payload_reap_to_refill_return=refill[1][0] - last,
        last_payload_reap_to_pyadi_return=marks["pyadi_rx_done"][0] - last,
        last_payload_reap_to_receiver_return=marks["receiver_exit"][0] - last,
        total_payload_reap_to_next_submit_gap=sum(
            right["submit"] - left["reap"] for left, right in zip(iq, iq[1:])),
    )
    usb_metrics = {
        "bytes": {phase: sum(
            row["actual"] for row in in_call
            if start <= row["submit"] <= row["reap"] <= end
        ) for phase, start, end in (
            ("create", create[0][0], create[1][0]), ("refill", refill[0][0], refill[1][0]),
            ("metadata", marks["pyadi_rx_done"][0], marks["metadata_done"][0]),
            ("destroy", destroy[0][0], destroy[1][0]),
        )},
        "total_bytes": sum(row["actual"] for row in in_call),
    }
    return wall, cpu, usb, usb_metrics, iq, in_call


def summarize_mode(job, mode, devices):
    label = f"profile_{mode}"
    path = job / "results" / label
    require((path.parent / f"{label}.status.txt").read_text().strip() == "exit_status=0",
            f"Nonzero exit for {label}")
    header = read_json(path / "summary.json")
    before, after = (read_json(path / f"radio_{phase}.json") for phase in ("before", "after"))
    require(header["nice"] == 19 and header["cpu_affinity"] == [0, 1, 2, 3]
            and header["radio_readback_verified"] and all(not row["mismatches"] for row in after),
            "Execution or radio readback failed")
    uri_to_usbfs = {device["uri"]: device["usbfs"] for device in devices.values()}
    paths = [uri_to_usbfs[radio["identity"]["uri"]] for radio in before]
    require(header["counts"] == {"warmup": 8, "completed": 8, "error": 0} and header["forwards"] == 16
            and header["measured_window"]["opportunity_count"] == 16
            and header["measured_window"]["admitted"] == 8,
            "Unexpected frame, model or admission completion counts")
    verified_iq = header.get("verified_recorded_iq_arrays", 0)
    require(header["recorded_and_verified"] == (mode == "on") and verified_iq == (32 if mode == "on" else 0),
            "Unexpected recording results")
    evidence = job / "raw" / f"{label}.stages.json"
    profile = read_json(evidence)
    runner_hash = digest(BASELINE / "probes" / "live.py")
    require(profile["runner_sha256"] == runner_hash and profile["probe_sha256"] == digest(PROFILE / "probe.py"),
            "Instrumented runner differs from the published probe or frozen baseline")
    captures = {row["receiver_start_ns"]: row for row in profile["captures"]}
    frames = read_jsonl(path / "frames.jsonl")
    require(len(captures) == len(profile["captures"]) == 32 and len(frames) == 16,
            "Profile did not cover both receivers of every frame")
    trace = job / "raw" / f"{label}.usb.tsv"
    transfers = read_trace(trace, paths)
    per_radio = {name: defaultdict(list) for name in ("r0", "r1", "last_return")}
    chunks_ns, same_pair_overlap_ns, pair_ns = [], [], []
    pair_lifecycle_subtracted_ns = []
    usb_in_captures = []
    bytes_by_stage = Counter()
    for frame in frames:
        if frame["epoch"] != "measured":
            continue
        pair_ns.append(frame["acquisition_ns"])
        observed = [captures[radio["start_ns"]] for radio in frame["radios"]]
        require(len(observed) == len(paths) == 2, "Expected two receivers per pair")
        last_return = max(range(2), key=lambda index: observed[index]["marks"]["receiver_exit"][0])
        pair_iq = []
        lifecycle_subtracted_ends = []
        for index, (capture, radio, usbfs) in enumerate(zip(observed, frame["radios"], paths, strict=True)):
            require(uri_to_usbfs[capture["uri"]] == usbfs, "Profile receiver and USB identity disagree")
            wall, cpu, usb, metrics, iq, in_call = profile_capture(capture, radio, transfers[usbfs])
            data = dict(wall=wall, cpu=cpu, usb=usb)
            for name, value in data.items():
                per_radio[f"r{index}"][name].append(value)
                if index == last_return:
                    per_radio["last_return"][name].append(value)
            pair_iq.append(iq)
            chunks_ns.extend(row["reap"] - row["submit"] for row in iq)
            usb_in_captures.extend(in_call)
            bytes_by_stage.update(metrics["bytes"])
            bytes_by_stage["scored_capture_total"] += metrics["total_bytes"]
            lifecycle_subtracted_ends.append(
                capture["marks"]["receiver_exit"][0] - wall["buffer_lifecycle_create_and_destroy"]
            )
        latest_return_ns = observed[last_return]["marks"]["receiver_exit"][0]
        pair_lifecycle_subtracted_ns.append(pair_ns[-1] - latest_return_ns + max(lifecycle_subtracted_ends))
        same_pair_overlap_ns.append(sum(
            max(0, min(a["reap"], b["reap"]) - max(a["submit"], b["submit"]))
            for a in pair_iq[0] for b in pair_iq[1]))
    window = header["measured_window"]
    scored_urbs = [row for rows in transfers.values() for row in rows
                   if window["start_ns"] <= row["reap"] <= window["drained_ns"]]
    require(len(usb_in_captures) == len(scored_urbs)
            and sum(row["actual"] for row in scored_urbs) == bytes_by_stage["scored_capture_total"]
            and len(chunks_ns) == 64, "Missing or extraneous USB transfer observations")
    with (path.parent / f"{label}.monitor.tsv").open(newline="") as stream:
        host = list(csv.DictReader(stream, delimiter="\t"))
    scored_host = [row for row in host if window["start_ns"] <= int(row["monotonic_ns"]) <= window["drained_ns"]]
    require(len(scored_host) >= 2, "Host monitoring omitted the scoring window")
    require(all(int(row["throttled"].split("=")[1], 0) & 0xf == 0 for row in scored_host),
            "Active Pi limit during scoring")
    return dict(
        counts=header["counts"], opportunities=window["opportunity_count"], busy=window["busy"],
        verified_recorded_iq_arrays_including_warmup=verified_iq,
        pair_acquisition=time_stats(pair_ns),
        arithmetic_pair_acquisition_with_native_create_and_destroy_subtracted=time_stats(
            pair_lifecycle_subtracted_ns),
        per_receiver={radio: {name: stats(samples) for name, samples in values.items()}
                      for radio, values in per_radio.items()},
        payload_urb_submit_to_reap=time_stats(chunks_ns),
        two_radio_payload_urb_interval_overlap=time_stats(same_pair_overlap_ns),
        observed_scored_usb_bytes=dict(bytes_by_stage),
        host_samples_during_scoring=dict(
            count=len(scored_host),
            temperatures_c=[int(row["temp_milli_c"]) / 1e3 for row in scored_host],
            arm_clock_hz=[int(row["arm_clock_hz"]) for row in scored_host],
            historical_limit_codes=sorted({row["throttled"].split("=")[1] for row in scored_host}),
        ),
        archived_iq=header.get("archive", {}).get("allocated_bytes", 0),
        radio_readbacks_unchanged=header["radio_readback_verified"],
        input_hashes=header["verified_input_sha256"], binding_hashes=profile["binding_sha256"],
        evidence_hashes={str(file.relative_to(job)): digest(file) for file in (
            evidence, trace, path / "summary.json", path / "frames.jsonl")},
    )


def summarize(job):
    before, after = (read_json(job / "raw" / f"usb_devices_{phase}.json") for phase in ("before", "after"))
    require(len(before) == 2 and before == after, "USB topology or radio identity changed")
    checks = [(job / "raw" / f"{phase}_runner_hash_check.txt").read_text()
              for phase in ("before", "after")]
    require(checks[0] == checks[1] and "probes/live.py: OK" in checks[0], "Runner hash check failed")
    profiles = {mode: summarize_mode(job, mode, before) for mode in ("off", "on")}
    require(all(profiles["off"][key] == profiles["on"][key] for key in ("input_hashes", "binding_hashes")),
            "Inputs or bindings changed between modes")
    return dict(
        frozen_runner_sha256=digest(BASELINE / "probes" / "live.py"),
        usb_observer_sha256=checks[0].splitlines()[-1].split()[0],
        instrumented=profiles,
        historical_uninstrumented={mode: baseline_timing(BASELINE, mode) for mode in ("off", "on")},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="mirror of the isolated profile job")
    print(json.dumps(summarize(parser.parse_args().job), sort_keys=True, indent=2))
