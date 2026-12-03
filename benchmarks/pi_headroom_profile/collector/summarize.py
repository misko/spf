"""Verify and summarize five matched live collector rounds."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
ONEBLOCK = HERE.parents[1] / "pi_oneblock_4hz"
sys.path.insert(0, str(ONEBLOCK / "qualification"))
from trim_effects import trim_effects
from verify import check, json_lines, percentiles, verify_trial


TICKS = 80
WARMUP = 8
COLLECTOR_HASH = "8cdad708d862e97ebf0675c167d9904472dfca2e55d04d2f5a2f9e27104730f4"
MODES = ("frozen", "owned-iq")
METRICS = (
    "tick_to_bearing_ms", "tick_to_owned_iq_ms", "dispatch_to_owned_iq_ms", "tick_to_snapshots_ready_ms",
    "collector_render_ms", "render_start_to_features_ready_ms", "claim_to_processing_release_ms",
    "forward_ms", "pf_update_estimate_ms", "output_gap_ms",
)
SUMMARY_KEYS = (
    "samples_per_channel", "verified_input_sha256", "resolved_spf_init", "recorded_and_verified",
    "acquisition_capacity", "downstream_capacity", "opportunity_hz", "audit_features", "pair_poll_ms",
    "nice", "cpu_affinity", "torch_threads", "torch_interop_threads", "numba_threads", "numba_threading_layer",
    "aten_cpu_capability_environment", "torch_cpu_capability",
)


def read_json(path):
    return json.loads(path.read_text())


def shared_inputs(run):
    summary = read_json(run / "summary.json")
    binding = read_json(run / "live_admission.json")
    summary_pf = {key: value for key, value in summary["pf"].items() if key != "trajectory_steps"}
    ignored = {"ticks", "session_id", "pid", "collector_mode", "collector_sha256"}
    trial = {key: value for key, value in summary["oneblock_trial"].items() if key not in ignored}
    return dict(**{key: summary[key] for key in SUMMARY_KEYS}, pf=summary_pf, oneblock_trial=trial,
                pinned_usb_bindings=binding["pinned_usb_bindings"])


def verify_arm(run, mode):
    verified = verify_trial(run, TICKS, WARMUP, record=False, require_release=True)
    trim = trim_effects(run)
    summary = read_json(run / "summary.json")
    lifecycle = json_lines(run / "lifecycle.jsonl")
    start = next(row for row in lifecycle if row["event"] == "run_start")
    expected_hash = COLLECTOR_HASH if mode == "owned-iq" else None
    for source in (start, summary["oneblock_trial"], read_json(run / "live_admission.json")["oneblock_trial"]):
        check(source["collector_mode"] == mode and source.get("collector_sha256") == expected_hash,
              f"{run.name}: collector identity differs")
    check(trim["trim_interval_completed_pairs"] == 64, f"{run.name}: unexpected trim interval")
    measured = [row for row in json_lines(run / "frames.jsonl") if row["epoch"] == "measured"]
    dispatch = {row["capture_id"]: row["decision_ns"] for row in json_lines(run / "opportunities.jsonl")
                if row["epoch"] == "measured" and row["outcome"] == "admitted"}
    acquisition = [row["at_ns"] - dispatch[row["capture_id"]] for row in lifecycle
                   if row["epoch"] == "measured" and row["event"] == "acquisition_release"]
    check(len(measured) >= 2 and len(acquisition) == len(dispatch) and min(acquisition) >= 0,
          f"{run.name}: insufficient estimates or invalid acquisition timing")
    verified["dispatch_to_owned_iq_ms"] = percentiles(acquisition, 1e6)
    verified["collector_render_ms"] = percentiles((row["render_record_ns"] for row in measured), 1e6)
    verified["allocator_trim"] = trim
    verified["host_start"] = summary["host_start"]
    verified["host_end"] = summary["host_end"]
    return verified


def metrics(arm):
    timing = {f"{name}.{quantile}": arm[name][quantile] for name in METRICS for quantile in ("p50", "p95", "max")}
    completed = arm["distinct_pairs_with_forward_and_pf_estimate"]
    processed_in_window = completed - arm["estimates_at_or_after_window_end"]
    return dict(**timing, completion_hz=arm["output_hz_per_window"],
                within_window_estimate_hz=processed_in_window / arm["measured_seconds"],
                first_to_last_output_hz=arm["output_hz_between_first_and_last"],
                skipped_ticks=arm["offered"] - completed,
                process_cpu_cores=arm["monitor"]["cpu_avg_cores"])


def distribution(values):
    return dict(median=median(values), min=min(values), max=max(values))


def compare_metrics(rounds):
    deltas = {}
    for metric in rounds[0]["metrics"]["frozen"]:
        frozen = [item["metrics"]["frozen"][metric] for item in rounds]
        owned = [item["metrics"]["owned-iq"][metric] for item in rounds]
        paired = [right - left for left, right in zip(frozen, owned, strict=True)]
        deltas[metric] = dict(frozen=distribution(frozen), owned_iq=distribution(owned),
                              owned_iq_minus_frozen=distribution(paired), paired_differences=paired)
    return deltas


def summarize(job):
    results = job / "results"
    schedule = [row.split("\t") for row in (HERE / "schedule.tsv").read_text().splitlines()]
    actual = [row.split("\t") for row in (results / "live_schedule.tsv").read_text().splitlines()]
    status = (results / "live_driver.status.txt").read_text().splitlines()
    check(status == [f"{name}_exit_status=0" for name in ("benchmark", "restoration", "postflight", "control")],
          f"Live driver failed: {status}")
    check(actual == [row + ["0"] for row in schedule], "Executed arms differ from the matched schedule")
    check(read_json(results / "radio_state_restored.json")["matches_preflight"], "Radio state differs after scoring")
    reference = shared_inputs(ONEBLOCK / "results/live_qualification_trim_quiet")
    rounds = []
    hashes = set()
    for index in range(5):
        pair = schedule[2 * index:2 * index + 2]
        order = [mode for _, mode, _ in pair]
        check({mode for _, mode, _ in pair} == set(MODES) and all(int(n) == index + 1 for n, _, _ in pair)
              and order[0] == MODES[index % 2], "Unbalanced schedule")
        arms = {}
        for _, mode, label in pair:
            run = results / label
            check(shared_inputs(run) == reference, f"{label}: inputs differ from the qualified quiet run")
            hashes.add((job / "raw" / f"{label}.runner.sha256").read_text())
            arms[mode] = verify_arm(run, mode)
        rounds.append(dict(round=index + 1, order=order, arms=arms,
                           metrics={mode: metrics(arm) for mode, arm in arms.items()}))
    check(len(hashes) == 1, "Runner or watchdog inputs differed between arms")
    return dict(rounds=rounds, paired_metrics=compare_metrics(rounds), common_inputs=reference,
                measured_ticks_per_arm=TICKS, warmup_pairs_per_arm=WARMUP)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="job directory containing results/ and raw/")
    args = parser.parse_args()
    print(json.dumps(summarize(args.job), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
