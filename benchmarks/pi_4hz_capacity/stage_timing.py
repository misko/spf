"""Recompute warm live Pi stage timings from saved frame and admission traces."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median


BENCHMARKS = Path(__file__).resolve().parents[1]
PERIOD_NS = 250_000_000
PERCENTILES = (50, 95, 99)


def read_jsonl(path):
    with path.open() as source:
        return [json.loads(line) for line in source]


def percentile(values, percent):
    ordered = sorted(values)
    lower, fraction = divmod(percent * (len(ordered) - 1), 100)
    if fraction == 0:
        return ordered[lower]
    return ordered[lower] + (ordered[lower + 1] - ordered[lower]) * fraction / 100


def stage_times(frame):
    radios = frame["radios"]
    if len(radios) != 2:
        raise ValueError("Expected a paired capture")
    latest_return = max(radio["refill_ns"] for radio in radios)
    latest_publish = max(frame["render_publish_ns_by_radio"])
    dispatch = frame["dispatch_ns"]
    ready = frame["capture_ready_ns"]
    finish = frame["finish_ns"]
    return {
        "due_to_dispatch": dispatch - frame["due_ns"],
        "dispatch_to_latest_pyadi_rx_return": latest_return - dispatch,
        "latest_pyadi_rx_return_to_capture_ready": ready - latest_return,
        "acquisition": ready - dispatch,
        "capture_ready_to_render_dispatch": frame["render_start_ns"] - ready,
        "render_dispatch_to_last_feature_publication": latest_publish - frame["render_start_ns"],
        "last_feature_publication_to_pair_ready": frame["pair_ready_ns"] - latest_publish,
        "pair_ready_to_forward_start": frame["nn_start_ns"] - frame["pair_ready_ns"],
        "fp32_forward": frame["forward_done_ns"] - frame["nn_start_ns"],
        "last_feature_publication_to_last_writer_done": frame["archive_done_ns"] - latest_publish,
        "forward_overlapping_any_writer": frame["nn_archive_overlap_ns"],
        "writer_join_after_wrapper": frame["archive_join_wait_ns"],
        "pf_update_and_estimate": finish - frame["checks_done_ns"],
        "render_dispatch_to_estimate": finish - frame["render_start_ns"],
        "capture_ready_to_estimate": finish - ready,
        "due_to_estimate": finish - frame["due_ns"],
    }


def admission_stage_times(frame, returns, released):
    # Follow the receiver whose result the admission controller recorded last.
    receiver = max(returns, key=returns.get)
    radio = frame["radios"][receiver]
    start = radio["start_ns"]
    refill = radio["refill_ns"]
    metadata = radio["metadata_done_ns"]
    destroyed = radio["buffer_destroyed_ns"]
    prepared = radio["prepared_ns"]
    snapshot = radio["snapshot_ns"]
    ready = frame["capture_ready_ns"]
    claim = frame["claim_ns"]
    return {
        "dispatch_to_critical_receiver_start": start - frame["dispatch_ns"],
        "critical_receiver_pyadi_rx": refill - start,
        "critical_receiver_rssi_gain": metadata - refill,
        "critical_receiver_buffer_destroy": destroyed - metadata,
        "critical_receiver_iq_conversion_and_validation": prepared - destroyed,
        "critical_receiver_phase_and_snapshot": snapshot - prepared,
        "critical_receiver_snapshot_to_pair_ready": ready - snapshot,
        "capture_ready_to_claim": claim - ready,
        "processing_claim_to_release": released - claim,
    }


def read_trial(path, admission):
    frames = [row for row in read_jsonl(path / "frames.jsonl") if not row["warmup"]]
    if len(frames) != 64 or any(row["status"] != "ok" for row in frames):
        raise ValueError(f"{path} must contain 64 successful scored estimates")

    counts = {"completed": len(frames)}
    returns = defaultdict(dict)
    releases = {}
    if admission:
        opportunities = [
            row for row in read_jsonl(path / "opportunities.jsonl") if row["epoch"] == "measured"
        ]
        outcomes = Counter(row["outcome"] for row in opportunities)
        counts.update(
            offered=len(opportunities),
            admitted=outcomes["admitted"],
            busy=outcomes["busy"],
            expired=outcomes["expired"],
        )
        if len(opportunities) != 128 or outcomes["admitted"] != len(frames):
            raise ValueError(f"{path} scoring counts do not match the successful estimates")
        for event in read_jsonl(path / "admission_events.jsonl"):
            if event["epoch"] != "measured":
                continue
            capture_id = event["capture_id"]
            if event["event"] == "capture_return":
                returns[capture_id][event["receiver"]] = event["at_ns"]
            if event["event"] == "processing_done":
                releases[capture_id] = event["at_ns"]

    samples = defaultdict(list)
    for frame in frames:
        measurements = stage_times(frame)
        if admission:
            capture_id = frame["capture_id"]
            result_times = returns[capture_id]
            if set(result_times) != {0, 1}:
                raise ValueError(f"{path} {capture_id} lacks both receiver returns")
            measurements.update(admission_stage_times(frame, result_times, releases[capture_id]))
        if min(measurements.values()) < 0:
            raise ValueError(f"{path} frame {frame['frame']} has inconsistent timestamps")
        for stage, duration in measurements.items():
            samples[stage].append(duration)
    return counts, samples


def mode_statistics(paths, admission):
    if len(paths) != 5:
        raise ValueError(f"Expected five timed trials, got {len(paths)}")
    stage_trials = defaultdict(dict)
    counts = {}
    for path in paths:
        counts[path.name], samples = read_trial(path, admission)
        for stage, durations in samples.items():
            stage_trials[stage][path.name] = durations

    stages = {}
    for stage, trials in stage_trials.items():
        pooled = [duration for trial in trials.values() for duration in trial]
        per_trial = {
            f"p{percent}": {
                name: percentile(durations, percent) / 1e6 for name, durations in trials.items()
            }
            for percent in PERCENTILES
        }
        stages[stage] = {
            "observations": len(pooled),
            "median_trial_percentiles_ms": {
                label: median(values.values()) for label, values in per_trial.items()
            },
            "trial_percentiles_ms": per_trial,
            "pooled_percentiles_ms": {
                f"p{percent}": percentile(pooled, percent) / 1e6 for percent in PERCENTILES
            },
            "minimum_ms": min(pooled) / 1e6,
            "maximum_ms": max(pooled) / 1e6,
            "at_most_250_ms": sum(duration <= PERIOD_NS for duration in pooled),
            "at_most_500_ms": sum(duration <= 2 * PERIOD_NS for duration in pooled),
        }
    return {"counts_by_trial": counts, "stages": stages}


def main():
    output = {
        "method": {
            "sources": ["../pi_admission_4hz/results/trial_*", "../pi_live_dual_usb/results/trial_*"],
            "timing_denominator": "64 completed pairs per trial after excluding warmup, "
            "five trials per mode per benchmark, 320 pooled completed pairs per mode per benchmark.",
            "admission_denominator": "128 opportunities per 32 seconds in each 4 Hz trial.",
            "percentiles": "Linear interpolation at (n - 1) × p / 100 in sorted observations. "
            "Median trial percentiles take the median of five separately calculated trial values.",
            "overlap": "Stage timings include concurrent work and report separate percentiles.",
            "pyadi_return": "Host time immediately after PyADI rx() returns, including initial "
            "buffer creation, refill, and PyADI unpacking.",
            "critical_receiver": "The receiver whose result the admission controller records "
            "last for that pair.",
            "processing_release": "Controller processing_done timestamp after the estimate and "
            "both writers complete, including runner work before that event.",
        },
    }
    for study, admission in (("pi_admission_4hz", True), ("pi_live_dual_usb", False)):
        results = BENCHMARKS / study / "results"
        output[study] = {
            mode: mode_statistics(sorted(results.glob(f"trial_*_{mode}")), admission)
            for mode in ("off", "on")
        }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
