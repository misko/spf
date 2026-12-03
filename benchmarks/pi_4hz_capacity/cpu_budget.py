"""Calculate approximate per-pair process CPU from saved admission trials."""

import csv
import json
from pathlib import Path
from statistics import median


RESULTS = Path(__file__).resolve().parents[1] / "pi_admission_4hz" / "results"
TARGET_HZ = 4
CORES = 4


def read_tsv(path):
    with path.open() as source:
        return list(csv.DictReader(source, delimiter="\t"))


def trial_budget(name):
    run = RESULTS / name
    summary = json.loads((run / "summary.json").read_text())
    window = summary["measured_window"]
    samples = [
        (int(row["monotonic_ns"]), int(row["main_cpu_ticks"]), int(row["clock_ticks_per_second"]))
        for row in read_tsv(run.with_suffix(".monitor.tsv"))
        if window["start_ns"] <= int(row["monotonic_ns"]) <= window["drained_ns"]
        and int(row["main_cpu_ticks"]) >= 0
    ]
    with (run / "frames.jsonl").open() as source:
        frames = [json.loads(line) for line in source]
    scored = [frame for frame in frames if not frame["warmup"] and frame["status"] == "ok"]
    if len(samples) < 2 or len(scored) != window["completed"]:
        raise ValueError(f"Incomplete scored evidence for {name}")
    first_ns, first_ticks, ticks_per_second = samples[0]
    last_ns, last_ticks, _ = samples[-1]
    if ticks_per_second <= 0 or any(
        end_ns <= start_ns or end_ticks < start_ticks or end_hz != ticks_per_second
        for (start_ns, start_ticks, _), (end_ns, end_ticks, end_hz) in zip(samples, samples[1:])
    ):
        raise ValueError(f"Invalid CPU counter sequence for {name}")
    completed = sum(first_ns <= frame["finish_ns"] < last_ns for frame in scored)
    if completed == 0:
        raise ValueError(f"No completed pair in the sampled interval for {name}")
    seconds = (last_ns - first_ns) / 1e9
    ticks = last_ticks - first_ticks
    cpu_seconds = ticks / ticks_per_second
    return {
        "trial": name,
        "scored_start_ns": window["start_ns"],
        "scored_drain_end_ns": window["drained_ns"],
        "scored_pairs_completed": len(scored),
        "monitor_samples": len(samples),
        "first_sample_ns": first_ns,
        "last_sample_ns": last_ns,
        "sample_span_seconds": seconds,
        "completed_pairs_in_sample_span": completed,
        "process_tick_delta": ticks,
        "clock_ticks_per_second": ticks_per_second,
        "process_cpu_seconds": cpu_seconds,
        "process_cpu_cores": cpu_seconds / seconds,
        "core_ms_per_completed_pair": 1000 * cpu_seconds / completed,
    }


def trial_distribution(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def main():
    order = read_tsv(RESULTS / "trial_order.tsv")
    result = {
        "source": "../pi_admission_4hz/results, successful trials listed in trial_order.tsv",
        "method": {
            "counter": "Process user + system CPU ticks over all threads, sampled from /proc/<pid>/stat.",
            "sample_span": "First to last valid monitor sample inside the scored window plus drain.",
            "denominator": "Successful non-warmup estimates with finish timestamps in [first sample, last sample).",
            "summary": "Median and range over the five per-trial ratios in each mode.",
            "projection": "Multiply the measured core-ms/pair by the hypothetical pair rate and divide by 1000.",
        },
        "limits": [
            "The approximately two-second sampling grid can count partial work at either boundary. These are average process CPU costs, not per-pair CPU measurements.",
            "Process CPU includes benchmark validation and hashing, runtime helper work, and system CPU charged to the process. It excludes the watchdog, separately scheduled kernel workers, and other host processes.",
            "The 4 Hz projection holds observed CPU cost per pair constant. Work and contention can change with cadence and receiver lifecycle. It does not measure sustained 4 Hz or latency headroom.",
        ],
        "target_hz": TARGET_HZ,
        "affinity_cores": CORES,
        "capacity_core_ms_per_pair_at_target": 1000 * CORES / TARGET_HZ,
        "modes": {},
    }
    for mode in ("off", "on"):
        names = [row["name"] for row in order if row["record"] == mode and row["exit_status"] == "0"]
        if len(names) != 5:
            raise ValueError(f"Expected five successful recording-{mode} timing trials")
        trials = [trial_budget(name) for name in names]
        costs = [trial["core_ms_per_completed_pair"] for trial in trials]
        result["modes"][mode] = {
            "core_ms_per_completed_pair": trial_distribution(costs),
            "process_cpu_cores": trial_distribution([trial["process_cpu_cores"] for trial in trials]),
            "projected_process_cpu_cores_at_target": trial_distribution([cost * TARGET_HZ / 1000 for cost in costs]),
            "trials": trials,
        }
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
