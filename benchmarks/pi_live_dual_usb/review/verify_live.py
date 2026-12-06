"""Recompute live timing and check the saved capture, archive and DSP evidence."""

import argparse
from ast import literal_eval
from collections import Counter
import csv
from datetime import datetime
from hashlib import file_digest
import json
import math
from pathlib import Path
import re
from statistics import median
from struct import iter_unpack
from zipfile import ZipFile

import yaml


JOB = Path(__file__).resolve().parents[1]
PERIOD = 500_000_000
SAMPLES = 524_288
RADIOS = (
    ("usb:1.8.5", "1040007c4a94000211000b009186843ef2", "v0.63-plutoplus-spf-continuous-fast-scan"),
    ("usb:3.4.5", "104000bac4950008230026001b440a003a", "v0.59-plutoplus-spf-dual-rx-counter-fix"),
)
EXPECTED_SHA256 = {
    "capture.yaml": "92fcd62fcbb6f4f1ae9ef88936358b1c8979909a934529d90dd1f04c45151b72",
    "checkpoint_e1_s100000.pth": "8cc9e0e398ee3cc1f01202e27888ba0ef8be684ac8d079e94983186d99c31564",
    "config.yml": "c15bb160218b80c73a653cc7852e578006353a8f770b907e94c0e20b9c15515f",
    "segmentation.py": "516f0ad604ccc8d4091fe0a122aeb8d2dfc60e97d54f93af19c74e1fc7b74117",
    "windowed_preprocessing.py": "72631e543b295830c61602ad38fccca6b58f6cfda011e05eff843be87cb3affe",
}
SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def require(value, explanation):
    if not value:
        raise RuntimeError(explanation)


def read_json(path):
    return json.loads(path.read_text())


def file_hash(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def read_tsv(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def sorted_equal(values):
    return list(values) == sorted(values)


def quantiles(values):
    ordered = sorted(values)
    result = {}
    for name, probability in (("min", 0), ("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1)):
        rank = (len(ordered) - 1) * probability
        lo, hi = math.floor(rank), math.ceil(rank)
        result[name] = ordered[lo] + (rank - lo) * (ordered[hi] - ordered[lo])
    return result


def bounds(values):
    values = list(values)
    return [min(values), max(values)]


def verify_metadata(path, radios, rows):
    config = yaml.safe_load((path / "live_capture.yaml").read_text())
    require(config["n-records-per-receiver"] == rows and config["seconds-per-sample"] == 0.5
            and config["benchmark-heading-deg"] == 0 and not config["collector"]["kernel-buffer-count-programmed"],
            f"{path.name} unexpected live dataset metadata")
    for receiver, radio, theta in zip(config["receivers"], radios, (0, 0.5), strict=True):
        identity, state = radio["identity"], radio["state"]
        expected = {
            "receiver-uri": f"pluto://{identity['uri']}", "hardware-serial": identity["serial"],
            "firmware-version": identity["firmware"], "f-carrier": int(state["lo"]),
            "f-sampling": int(state["sample_rate"]), "bandwidth": int(state["bandwidth"]),
            "rx-gain-modes": [state["mode0"], state["mode1"]],
            "rx-gains": [float(state[key].split()[0]) for key in ("gain0", "gain1")],
            "filter_fir_en": 0, "rx-transport": "iio", "buffer-size": SAMPLES, "nelements": 2,
            "antenna-spacing-m": 0.043, "theta-in-pis": theta,
        }
        require(all(receiver[key] == value for key, value in expected.items()) and "direct-usb" not in receiver,
                f"{path.name} substituted or stale live metadata")


def verify_radio(path, previous=None, captured=False):
    admission = read_json(path / "live_admission.json")
    require(admission["paired_compatible"] and not admission["mismatches"]
            and not admission["incompatible_antenna_counts"], f"{path.name} radio admission failed")
    require(admission["libiio_version"][:2] == [0, 24] and not admission["libiio_metadata_buffer_available"],
            f"{path.name} did not use the ordinary IIO binding")
    radios = read_json(path / "radio_before.json")
    scans = [[f"voltage{index}", index, 16, True] for index in range(4)]
    required_state = {
        "lo": "2400000000", "sample_rate": "30720000", "sample_rate1": "30720000",
        "bandwidth": "18000000", "bandwidth1": "18000000", "fir": "0", "rx_powerdown": "0",
        "phase_inversion_debug_attr": "0", "dual_rx_debug_attr": "1",
        "mode0": "slow_attack", "mode1": "slow_attack",
    }
    static = []
    for radio, (uri, serial, firmware) in zip(radios, RADIOS, strict=True):
        identity, state = radio["identity"], radio["state"]
        require((identity["uri"], identity["serial"], identity["firmware"]) == (uri, serial, firmware)
                and identity["adc_scan_channels"] == scans, f"{path.name} radio identity or scan mask drift")
        require(all(state[key] == value for key, value in required_state.items())
                and all(float(gain.split()[0]) <= -80 for gain in state["tx"]["gains"])
                and not any(int(raw) for raw in state["tx"]["dds_raw"]), f"{path.name} unexpected RF state")
        static.append({name: value for name, value in state.items() if name not in ("gain0", "gain1")})
    if previous is not None:
        require(previous == static, f"Static RF state changed before {path.name}")
    if captured:
        after = read_json(path / "radio_after.json")
        for radio, before, state in zip(after, radios, static, strict=True):
            require(not radio.get("error") and not radio["mismatches"] and radio["identity"] == before["identity"]
                    and {name: radio["state"][name] for name in state} == state,
                    f"Static RF state changed in {path.name}")
    return static


def verify_radio_rows(row, prior, seen, label):
    radios = row["radios"]
    require(len(radios) == 2, f"{label} receiver count")
    for number, radio in enumerate(radios):
        moments = [row["dispatch_ns"], *(radio[key] for key in (
            "start_ns", "refill_ns", "metadata_done_ns", "buffer_destroyed_ns", "prepared_ns", "snapshot_ns",
        )), row["capture_ready_ns"]]
        require(sorted_equal(moments) and radio["start_ns"] < radio["refill_ns"], f"{label} receive timeline")
        require(radio["transport_iq_bytes"] == 2 * SAMPLES * 4 and radio["complex64_bytes"] == 2 * SAMPLES * 8
                and radio["hardware_sample_time_valid"] is False, f"{label} IQ buffer metadata")
        for key in ("rssis", "gains"):
            require(len(radio[key]) == 2 and all(map(math.isfinite, radio[key])), f"{label} invalid {key}")
        require(math.isfinite(radio["capture_unix_s"]), f"{label} invalid host refill realtime")
        iq_hash = radio["iq_sha256"]
        require(SHA256.fullmatch(iq_hash) and iq_hash not in seen, f"{label} repeated or invalid IQ digest")
        seen.add(iq_hash)
        expected_gap = None if prior is None else radio["refill_ns"] - prior["radios"][number]["refill_ns"]
        require(radio["refill_gap_ns"] == expected_gap and (expected_gap is None or expected_gap > 0),
                f"{label} refill sequence")


def verify_row(row, expected_index, warmup, earlier, seen, run):
    label = f"{run} pair {expected_index}"
    prior = earlier[-1] if earlier else None
    slot = expected_index if expected_index < warmup else expected_index - warmup
    require(row["frame"] == expected_index and row["slot"] == slot
            and row["warmup"] is (expected_index < warmup) and row["status"] == "ok", f"{label} slot or failure")
    if prior is not None:
        require(prior["finish_ns"] <= row["render_start_ns"]
                and prior["capture_ready_ns"] <= row["dispatch_ns"], f"{label} overlapping same-stage work")
        if expected_index == warmup:
            require(row["due_ns"] >= prior["finish_ns"], f"{label} warmup crossed the measured epoch")
        else:
            require(row["due_ns"] - prior["due_ns"] == PERIOD, f"{label} slot spacing")
        if len(earlier) > 1:
            require(row["dispatch_ns"] >= earlier[-2]["finish_ns"], f"{label} more than one prefetched pair")
    moments = tuple(row[key] for key in (
        "due_ns", "dispatch_ns", "capture_ready_ns", "render_start_ns", "pair_ready_ns", "wrapper_start_ns",
        "nn_start_ns", "forward_done_ns", "wrapper_done_ns", "archive_join_start_ns", "checks_done_ns", "finish_ns",
    ))
    require(sorted_equal(moments) and row["forward_done_ns"] > row["nn_start_ns"], f"{label} stage timeline")
    pubs, writers = row["render_publish_ns_by_radio"], row["archive_done_ns_by_radio"]
    require(len(pubs) == len(writers) == 2 and row["pair_ready_checks"] >= 1, f"{label} missing feature publication")
    for published, done in zip(pubs, writers, strict=True):
        require(row["render_start_ns"] <= published <= row["pair_ready_ns"]
                and published <= done <= row["checks_done_ns"], f"{label} writer timeline")
    require(row["archive_done_ns"] == max(writers), f"{label} writer completion")
    for key in ("single_likelihoods", "paired_likelihoods"):
        require(len(row[key]) == 2 and all(len(head) == 65 and all(math.isfinite(v) and v >= 0 for v in head)
                and abs(math.fsum(head) - 1) <= 1.1e-5 for head in row[key]), f"{label} invalid {key}")
    for key in ("mean", "variance"):
        require(len(row[key]) == 2 and all(map(math.isfinite, row[key])), f"{label} invalid PF {key}")
    verify_radio_rows(row, prior, seen, label)


def timings(row):
    begin, end, due = row["dispatch_ns"], row["finish_ns"], row["due_ns"]
    ready, render = row["capture_ready_ns"], row["render_start_ns"]
    starts = [radio["start_ns"] for radio in row["radios"]]
    refills = [radio["refill_ns"] for radio in row["radios"]]
    forward_start, forward_done = row["nn_start_ns"], row["forward_done_ns"]
    stage = {
        "acquisition": ready - begin,
        "render_to_bearing": end - render,
        "overlapped_service": max(ready - begin, end - render),
        "schedule_to_bearing": end - due,
        "elapsed": end - begin,
        "dispatch_delay": begin - due,
        "capture_ready_to_render": render - ready,
        "render_to_pair_ready": row["pair_ready_ns"] - render,
        "refill_skew": max(refills) - min(refills),
        "oldest_host_refill_to_bearing": end - min(refills),
        "nn_archive_overlap": max(0, min(forward_done, row["archive_done_ns"]) - forward_start),
    }
    require(all(value == row[f"{name}_ns"] for name, value in stage.items()), f"Stale timing fields in pair {row['frame']}")
    return {
        **stage,
        "slower_host_refill": max(end - start for start, end in zip(starts, refills, strict=True)),
        "last_host_refill_to_capture_ready": ready - max(refills),
        "slower_buffer_teardown": max(radio["buffer_destroyed_ns"] - radio["metadata_done_ns"] for radio in row["radios"]),
        "actual_forward": forward_done - forward_start,
        "writer_join_wait": row["archive_join_wait_ns"],
    }


def verify_archive(path, record, summary, rows):
    hashes_file = path / "archive_hashes.json"
    require(summary["recorded_and_verified"] is record, f"{path.name} wrong recording arm")
    if not record:
        require(not hashes_file.exists() and not (path / "iq.zarr").exists() and "archive" not in summary,
                f"{path.name} recording-off archive exists")
        return None
    expected = [dict(frame=row["frame"], receiver=number, sha256=radio["iq_sha256"])
                for row in rows for number, radio in enumerate(row["radios"])]
    require(read_json(hashes_file) == expected, f"{path.name} readback differs from live IQ")
    archive = summary["archive"]
    require(archive["verified_iq_arrays"] == summary["verified_recorded_iq_arrays"] == len(expected)
            and len(archive["geometry"]) == 2 and archive["allocated_bytes"] > 0, f"{path.name} archive count")
    for geometry in archive["geometry"]:
        require(geometry["shape"] == [len(rows), 2, SAMPLES] and geometry["dtype"] == "<c8"
                and geometry["chunks"] == [1, 2, SAMPLES // 2]
                and geometry["compressor"] == dict(id="blosc", cname="zstd", clevel=1, shuffle=2, blocksize=0),
                f"{path.name} archive geometry or codec")
    return archive


def verify_monitor(path, first_due_ns, finish_ns):
    rows = read_tsv(path.with_suffix(".monitor.tsv"))
    require(len(rows) >= 2 and sorted_equal([datetime.fromisoformat(row["utc"]) for row in rows]),
            f"{path.name} incomplete host monitoring")
    keys = ("rss_sum_kib", "mem_available_kib", "temp_milli_c", "arm_clock_hz", "read_bytes", "write_bytes")
    result = {"samples": len(rows), **{key: bounds(int(row[key]) for row in rows) for key in keys},
              "load_1m": bounds(float(row["load_1m"]) for row in rows),
              "throttle_flags": sorted({row["throttled"] for row in rows})}
    if "main_cpu_ticks" in rows[0]:
        scored = [row for row in rows if first_due_ns <= int(row["monotonic_ns"]) <= finish_ns
                  and int(row["main_cpu_ticks"]) >= 0]
        if len(scored) >= 2:
            tick_rate = int(scored[0]["clock_ticks_per_second"])
            require(all(int(row["clock_ticks_per_second"]) == tick_rate for row in scored), f"{path.name} CPU monitor changed units")
            cpu = []
            for previous, current in zip(scored, scored[1:]):
                elapsed = int(current["monotonic_ns"]) - int(previous["monotonic_ns"])
                ticks = int(current["main_cpu_ticks"]) - int(previous["main_cpu_ticks"])
                require(elapsed > 0 and ticks >= 0, f"{path.name} CPU monitor went backward")
                cpu.append(1e9 * ticks / (tick_rate * elapsed))
            result["sampled_cpu_cores_in_scored_window"] = {"median": median(cpu), "range": bounds(cpu)}
    return result


def verify_case(path, mode, previous, seen):
    require(path.with_suffix(".status.txt").read_text().strip() == "exit_status=0", f"{path.name} process failure")
    verify_radio(path, previous, captured=True)
    summary = read_json(path / "summary.json")
    audit = path.name.startswith("audit_")
    warmup, scored = (2, 4) if audit and mode == "off" else (8, 64)
    verify_metadata(path, read_json(path / "radio_before.json"), rows=warmup + scored)
    settings = {
        "counts": dict(warmup=warmup, completed=scored, error=0), "forwards": warmup + scored,
        "target_hz": 2, "prefetch": 1, "overlap_archive": True, "audit_features": audit,
        "pair_poll_ms": 2, "samples_per_channel": SAMPLES, "skipped_scheduled_slots": 0,
        "torch_threads": 4, "torch_interop_threads": 1, "numba_threads": 2, "numba_threading_layer": "omp",
        "cpu_affinity": [0, 1, 2, 3], "nice": 19, "radio_readback_verified": True,
        "hardware_sample_timing_valid": False, "hardware_sample_drops": None,
        "pf": dict(particles=32768, seed=0, dt=1, noise_std=[0.075, 0.001]),
    }
    for name, expected in settings.items():
        require(summary[name] == expected, f"{path.name} unexpected {name}: {summary[name]!r}")
    require(all(summary["verified_input_sha256"][key] == sha for key, sha in EXPECTED_SHA256.items())
            and summary["resolved_spf_init"].endswith("/2026_11_29_dsp_promotion/promoted/spf/__init__.py"),
            f"{path.name} source or model mismatch")
    queue = summary["queue"]
    require((queue["transport"], queue["class"], queue["implementation"]) == (
            "thread", "queue_adapter.InProcessQueue", "queue.Queue")
            and queue["queue_owner_pid"] == queue["process_id"] > 0, f"{path.name} incorrect queue")
    rows = [json.loads(line) for line in (path / "frames.jsonl").read_text().splitlines()]
    require(len(rows) == warmup + scored, f"{path.name} missing rows")
    for index, row in enumerate(rows):
        verify_row(row, index, warmup, rows[max(0, index - 2):index], seen, path.name)
    measured = rows[warmup:]
    per_frame = [timings(row) for row in measured]
    timing_ms = {key: quantiles([values[key] / 1e6 for values in per_frame]) for key in per_frame[0]}
    for key, percentiles in timing_ms.items():
        if f"{key}_ms" in summary["timing"]:
            require(all(math.isclose(value, summary["timing"][f"{key}_ms"][name], abs_tol=1e-8)
                        for name, value in percentiles.items()), f"{path.name} bad computed {key} summary")
    deadlines = sum(row["finish_ns"] - row["due_ns"] <= PERIOD for row in measured)
    late_dispatches = sum(row["dispatch_ns"] - row["due_ns"] >= PERIOD for row in measured)
    gaps = [second["finish_ns"] - first["finish_ns"] for first, second in zip(measured, measured[1:])]
    cadence = (scored - 1) * 1e9 / sum(gaps)
    require(deadlines == summary["deadline_met"] and late_dispatches == summary["late_by_period_at_dispatch"]
            and math.isclose(cadence, summary["bearing_completion_hz"])
            and sum(gap > PERIOD for gap in gaps) == summary["bearing_gaps_over_period"],
            f"{path.name} inconsistent deadline or cadence counts")
    archive = verify_archive(path, mode == "on", summary, rows)
    slowest = sorted(zip(measured, per_frame, strict=True), key=lambda entry: entry[1]["schedule_to_bearing"], reverse=True)[:3]
    return rows, {
        "recording": mode, "warmup": warmup, "scored": scored, "forwards": len(rows),
        "first_due_ns": rows[0]["due_ns"], "last_finish_ns": rows[-1]["finish_ns"],
        "deadline_met": deadlines, "late_dispatches": late_dispatches,
        "acquisition_longer_than_processing": sum(row["acquisition"] > row["render_to_bearing"] for row in per_frame),
        "cadence_hz": cadence, "gaps_over_500_ms": sum(gap > PERIOD for gap in gaps),
        "estimate_gap_ms": quantiles([gap / 1e6 for gap in gaps]),
        "capture_prefetched_during_previous_processing": sum(
            min(second["capture_ready_ns"], first["finish_ns"]) > max(second["dispatch_ns"], first["render_start_ns"])
            for first, second in zip(measured, measured[1:])
        ),
        "two_receivers_overlapping_host_refills": sum(
            max(radio["start_ns"] for radio in row["radios"]) < min(radio["refill_ns"] for radio in row["radios"])
            for row in measured
        ),
        "archive": archive, "timing_ms": timing_ms,
        "monitor": verify_monitor(path, measured[0]["due_ns"], measured[-1]["finish_ns"]),
        "stage_headroom_ms": 500 - timing_ms["overlapped_service"]["p95"],
        "deadline_headroom_ms": 500 - timing_ms["schedule_to_bearing"]["p95"],
        "first_last_scheduled_latency_ms": [per_frame[index]["schedule_to_bearing"] / 1e6 for index in (0, -1)],
        "missed_slots": [row["slot"] for row in measured if row["finish_ns"] - row["due_ns"] > PERIOD],
        "slowest_scheduled_slots": [{"slot": row["slot"], **{name: value / 1e6 for name, value in metrics.items()}}
                                    for row, metrics in slowest],
    }


def verify_audit(path, mode, state, seen):
    rows, result = verify_case(path, mode, state, seen)
    audit = read_json(path / "raw_stage_audit.json")
    writers = [f"writer-r{number}_0" for number in range(2)]
    require(audit["passed"] and audit["off_mode_archive_setup_and_store_tripwires"] is (mode == "off")
            and audit["baseline_source"].endswith("/2026_11_29_dsp_promotion/baseline/spf/dataset"),
            f"{path.name} missing archive or reference checks")
    require(audit["routes"] == {"numba_detrend": dict.fromkeys(writers, len(rows)),
                                "outer_numpy_fallback": {}, "guard_numpy_fallback": {}},
            f"{path.name} unexpected detrend dispatch routes")
    require(set(audit["rows"]) == {"detrend", "beam", "stats"}, f"{path.name} missing stage evidence")
    for stage, values in audit["rows"].items():
        require({name: len(entries) for name, entries in values.items()} == dict.fromkeys(writers, len(rows)),
                f"{path.name} incomplete {stage} call counts")
        for entries in values.values():
            require(all(entry["matches_reference"] and entry["input_unchanged"] and not entry["input_alias"]
                        and SHA256.fullmatch(entry["output_sha256"]) for entry in entries),
                    f"{path.name} {stage} byte or ownership mismatch")
    for number, writer in enumerate(writers):
        matches = [audit["rows"][stage][writer] for stage in ("detrend", "beam", "stats")]
        for row, detrend, beam, stats in zip(rows, *matches, strict=True):
            require(detrend["input_shas"] == [row["radios"][number]["iq_sha256"]]
                    and detrend["output_shape"] == [2, SAMPLES] and detrend["output_dtype"] == "<c8"
                    and beam["input_shas"][-1] == stats["input_shas"][0] == detrend["output_sha256"]
                    and beam["output_dtype"] == stats["output_dtype"] == "<f4"
                    and beam["output_shape"][1] == 256 and stats["output_shape"] == [256, 3],
                    f"{path.name} {writer} stage fingerprints don't trace the captured input")
    result["reference_comparisons_by_stage"] = dict.fromkeys(audit["rows"], 2 * len(rows))
    return result


def summarize(trials):
    supports = {}
    for mode in ("on", "off"):
        runs = [value for value in trials.values() if value["recording"] == mode]
        counts = Counter()
        for run in runs:
            counts.update({name: run[name] for name in (
                "warmup", "scored", "forwards", "deadline_met", "late_dispatches", "gaps_over_500_ms",
                "capture_prefetched_during_previous_processing", "two_receivers_overlapping_host_refills",
                "acquisition_longer_than_processing",
            )})
        timing = {}
        for name in runs[0]["timing_ms"]:
            timing[name] = {}
            for percentile in runs[0]["timing_ms"][name]:
                values = [run["timing_ms"][name][percentile] for run in runs]
                timing[name][percentile] = {"median": median(values), "range": bounds(values)}
        supports[mode] = {
            "trial_count": len(runs), **counts, "timing_ms": timing,
            "cadence_hz": bounds(run["cadence_hz"] for run in runs),
            "stage_headroom_ms": {"median": median(run["stage_headroom_ms"] for run in runs),
                                  "range": bounds(run["stage_headroom_ms"] for run in runs)},
            "deadline_headroom_ms": {"median": median(run["deadline_headroom_ms"] for run in runs),
                                     "range": bounds(run["deadline_headroom_ms"] for run in runs)},
        }
    return supports


def verify_craft_likelihoods(path, name):
    with ZipFile(path) as archive:
        array = archive.read(f"{name}.npy")
    require(array[:8] == b"\x93NUMPY\x01\x00", f"{path} unexpected array format")
    payload_start = 10 + int.from_bytes(array[8:10], "little")
    header = literal_eval(array[10:payload_start].decode("ascii"))
    payload = array[payload_start:]
    require(header == dict(descr="<f4", fortran_order=False, shape=(72, 2, 65))
            and len(payload) == 72 * 2 * 65 * 4 and all(math.isfinite(value) for value, in iter_unpack("<f", payload)),
            f"{path} invalid {name} craft likelihoods")
    return payload


def verify_same_capture_replay(results):
    capture_path = results / "audit_on"
    capture_rows = [json.loads(line) for line in (capture_path / "frames.jsonl").read_text().splitlines()]
    capture_iq = [[radio["iq_sha256"] for radio in line["radios"]] for line in capture_rows]
    capture_timestamps = [[radio["capture_unix_s"] for radio in line["radios"]] for line in capture_rows]
    replay_rows, rendered, craft, steering = {}, {}, {}, {}
    for arm in ("baseline", "promoted"):
        path = results / f"archived_live_{arm}"
        require(path.with_suffix(".status.txt").read_text().strip() == "exit_status=0", f"{arm} replay failed")
        summary = read_json(path / "summary.json")
        require(summary["resolved_spf_init"].endswith(f"/2026_11_29_dsp_promotion/{arm}/spf/__init__.py")
                and summary["radio_contexts_opened"] == 0 and summary["audit_features"] and summary["forwards"] == 72
                and not summary["live_acquisition_included"] and not summary["recorded_and_verified"], f"Wrong {arm} replay workload")
        expected_inputs = {"input/capture.yaml": file_hash(capture_path / "live_capture.yaml"),
                           "model/config.yml": EXPECTED_SHA256["config.yml"],
                           "model/checkpoint_e1_s100000.pth": EXPECTED_SHA256["checkpoint_e1_s100000.pth"]}
        require(summary["verified_input_sha256"] == expected_inputs, f"Wrong {arm} replay inputs")
        steering[arm] = summary["steering_sha256"]
        rows = [json.loads(line) for line in (path / "frames.jsonl").read_text().splitlines()]
        require(len(rows) == 72 and all(row["frame"] == index and row["status"] == "ok"
                and [radio["source_index"] for radio in row["radios"]] == [index, index]
                for index, row in enumerate(rows)), f"Wrong {arm} replay frame sequence")
        require([[radio["iq_sha256"] for radio in row["radios"]] for row in rows] == capture_iq
                and [[radio["source_timestamp_s"] for radio in row["radios"]] for row in rows] == capture_timestamps,
                f"{arm} replay source differs from the live capture")
        replay_rows[arm] = rows
        rendered[arm] = read_json(path / "rendered_fields.json")
        require(len(rendered[arm]) == 2 and all(len(fields) == 72 and all(fields) for fields in rendered[arm]),
                f"Missing {arm} rendered fields")
        for name in ("single", "paired"):
            craft[arm, name] = verify_craft_likelihoods(path / "craft_likelihoods.npz", name)
    require(rendered["baseline"] == rendered["promoted"] and steering["baseline"] == steering["promoted"]
            and all(craft["baseline", name] == craft["promoted", name] for name in ("single", "paired")),
            "Same-capture replay changed rendered fields or craft likelihoods")
    keys = ("model_input_sha256", "model_output_sha256", "north_likelihood_sha256",
            "single_likelihoods", "paired_likelihoods", "mean", "variance")
    proof = read_json(results / "archived_live_parity.json")
    require(proof["passed"] and proof["pairs"] == 72 and len(proof["exact"]) == 20 and all(proof["exact"].values())
            and not proof["headline_timing"] and proof["replay_logic_sha256"] == file_hash(JOB.parent / "pi_no_record/runner/replay.py"),
            "Pi same-capture archival replay parity failed")
    for reference, promoted in zip(replay_rows["baseline"], replay_rows["promoted"], strict=True):
        for before, after in zip(reference["radios"], promoted["radios"], strict=True):
            require(all(before[key] == after[key] for key in (
                "phase_sha256", "archived_phase_sha256", "source_metadata_sha256",
            )), "Same-capture replay changed source metadata or phase")
    require(all(left[key] == right[key] for left, right in zip(*replay_rows.values(), strict=True) for key in keys),
            "Same-capture replay changed model or PF outputs")
    live_match = {key: all(left[key] == right[key] for left, right in zip(capture_rows, replay_rows["promoted"], strict=True))
                  for key in keys}
    require(live_match == proof["capture_to_promoted_replay"], "Capture-to-replay check disagrees with Pi result")
    return {"archived_pairs": 72, "baseline_vs_promoted_exact": proof["exact"],
            "capture_vs_promoted_replay_exact": live_match}


def verify_manifest(manifest, directory):
    names = set()
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = Path(name)
        require(not path.is_absolute() and ".." not in path.parts and path not in names,
                f"Invalid manifest path {name}")
        require(file_hash(directory / path) == expected, f"{manifest.name} hash mismatch for {name}")
        names.add(path)
    require(names, f"Empty manifest {manifest}")
    return len(names)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--trials-only", action="store_true", help="verify available trial evidence during offline audit")
    parser.add_argument("--case", choices=["audit_off", "audit_on"] + [
        f"trial_{index:02}_{mode}" for index in range(1, 6) for mode in ("on", "off")])
    parser.add_argument("--results", type=Path, default=JOB / "results")
    args = parser.parse_args()
    results = args.results
    state = verify_radio(results / "preflight")
    verify_metadata(results / "preflight", read_json(results / "preflight/radio_before.json"), rows=72)
    if args.preflight:
        print(json.dumps({"passed": True, "static_radio_state": state}, indent=2))
        return
    seen = set()
    if args.case:
        mode = args.case.rsplit("_", 1)[1]
        path = results / args.case
        proof = verify_audit(path, mode, state, seen) if args.case.startswith("audit_") else verify_case(path, mode, state, seen)[1]
        print(json.dumps(proof, indent=2, allow_nan=False))
        return
    audits = {mode: verify_audit(results / f"audit_{mode}", mode, state, seen) for mode in ("off", "on")}
    order = read_tsv(results / "trial_order.tsv")
    expected = [(f"trial_{number:02}_{mode}", mode, "0") for number in range(1, 6) for mode in ("on", "off")]
    require([(row["name"], row["record"], row["exit_status"]) for row in order] == expected,
            "Trials failed or were not launched in the required alternating order")
    launch_and_exit = [datetime.fromisoformat(row[key]) for row in order for key in ("launched_utc", "completed_utc")]
    require(sorted_equal(launch_and_exit), "Trial wall-clock windows overlap")
    trials = {}
    previous_finish = max(audit["last_finish_ns"] for audit in audits.values())
    for label, mode, _ in expected:
        _, run = verify_case(results / label, mode, state, seen)
        require(previous_finish < run["first_due_ns"], f"Unexpected overlap or launch order for {label}")
        previous_finish = run["last_finish_ns"]
        trials[label] = run
    result = {"passed": True, "distinct_iq_arrays": len(seen), "audits": audits, "trials": trials, "by_mode": summarize(trials)}
    if args.trials_only:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    before, after = (read_json(results / f"preservation_{when}.json") for when in ("before", "after"))
    require(after["matches_before"] and not after["mismatches"]
            and all(after[key] == value for key, value in before.items()), "Pi preservation mismatch")
    frozen_lines = (JOB.parent / "pi_live_fastpaths/raw/frozen_after.sha256").read_text().splitlines()
    expected_frozen = {name: digest for digest, name in (line.split("  ", 1) for line in frozen_lines)}
    require(before["frozen_inputs"] == expected_frozen, "Pi frozen inputs differ from their prior qualification")
    verify_radio(results / "postflight", state)
    radio_pass = read_json(results / "radio_preservation.json")
    require(radio_pass["identities_match"] and radio_pass["observed_rf_state_matches"], "Pi RF preservation mismatch")
    result["pi_preservation_passed"] = True
    result["same_capture_replay"] = verify_same_capture_replay(results)
    result["verified_remote_evidence_files"] = verify_manifest(results.parent / "raw/remote_evidence.sha256", results.parent)
    result["verified_runner_files"] = verify_manifest(results.parent / "raw/runner.sha256", results.parent)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
