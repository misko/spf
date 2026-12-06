"""Reconstruct the collect-only and collect+freeze Pi soaks from mirrored evidence."""

import argparse
from collections import defaultdict
import csv
from hashlib import file_digest
from itertools import pairwise
import json
from pathlib import Path
import shlex
import sys


BENCHMARKS = Path(__file__).resolve().parents[2]
ONEBLOCK = BENCHMARKS / "pi_oneblock_4hz"
HEADROOM = BENCHMARKS / "pi_headroom_profile"
sys.path[:0] = [str(HEADROOM), str(HEADROOM / "collector"), str(ONEBLOCK / "qualification")]

from analyze_gc import gc_intervals, interval_timing, overlap_ns, read_run
from summarize import COLLECTOR_HASH, shared_inputs
from trim_effects import trim_effects
from verify import PERIOD_NS, check, percentiles, stopped_trial, verify_trial


BASELINE = HEADROOM / "collector/soak_evidence/results/live_collector_owned_iq_soak"
LABELS = {"control": "live_gc_collect", "freeze": "live_gc_freeze"}
TICKS = 7200
WARMUP = 8
NS_PER_MS = 1_000_000
KIB_PER_MIB = 1024
MATCHED_RUNNER_FILES = (
    "runner/run.py", "runner/run_capacity3.py", "runner/run_collector.py", "runner/run_trim.py",
    "collector/run_live.py", "cpu/collector.py", "cpu/snapshot.py", "pi/env.sh", "pi/phase.sh", "pi/restore_depth.sh",
)


def read_json(path):
    return json.loads(path.read_text())


def sidecar(run, suffix):
    return run.with_name(run.name + suffix)


def read_hashes(path):
    return {name: digest for digest, name in (line.split(maxsplit=1) for line in path.read_text().splitlines())}


def capture_settings(run):
    import yaml

    config = yaml.safe_load((run / "live_capture.yaml").read_text())
    for radio in config["receivers"]:
        # The captured gain is a live readback for channels set to AGC.
        radio["rx-gains"] = [gain if mode == "manual" else None
                             for mode, gain in zip(radio["rx-gain-modes"], radio["rx-gains"], strict=True)]
    return config


def matching_configuration(run, baseline, mode):
    check(shared_inputs(run) == shared_inputs(baseline), f"{run.name}: runtime or frozen inputs differ")
    check(capture_settings(run) == capture_settings(baseline),
          f"{run.name}: generated capture config differs")
    baseline_hashes = read_hashes(baseline.parents[1] / "raw" / f"{baseline.name}.runner.sha256")
    hashes = read_hashes(run.parents[1] / "raw" / f"{run.name}.runner.sha256")
    check(all(hashes[name] == baseline_hashes[name] for name in MATCHED_RUNNER_FILES),
          f"{run.name}: preserved runner modules differ from the owned-IQ baseline")
    adapter = "runner/run_gc_freeze.py"
    with (Path(__file__).resolve().parents[1] / adapter).open("rb") as source:
        check(hashes[adapter] == file_digest(source, "sha256").hexdigest(),
              f"{run.name}: the saved adapter source differs from the scored adapter")
    command = shlex.split(sidecar(run, ".command.txt").read_text())
    options = dict(zip(command[7::2], command[8::2], strict=True))
    check(command[:3] == ["taskset", "-c", "0-3"] and command[4:6] == ["-B", "-u"]
          and Path(command[6]).name == "run_gc_freeze.py" and len(options) == len(command[7::2]),
          f"{run.name}: unexpected command prefix")
    check(Path(options.pop("--out")).name == run.name and options.pop("--gc-mode") == mode,
          f"{run.name}: output path or GC mode does not match the arm")
    check(all(options[key] == expected for key, expected in (
        ("--mode", "pf"), ("--ticks", str(TICKS)), ("--warmup", str(WARMUP)),
        ("--snapshot-mode", "inference"), ("--restore-kernel-buffers", "4"),
    )), f"{run.name}: unexpected trial options")
    return {"command_prefix": command[:7], "options": options, "manifest": hashes}


def verify_job(job, baseline, arms):
    hashes = read_hashes(job / "evidence.sha256")
    for name, expected in hashes.items():
        with (job / name).open("rb") as source:
            check(file_digest(source, "sha256").hexdigest() == expected, f"Mirror checksum disagrees for {name}")
    results = job / "results"
    schedule = [line.split("\t") for line in (results / "live_schedule.tsv").read_text().splitlines()]
    expected_schedule = [[str(index), mode, label, "0" if arms[mode]["status"] == "completed"
                          else str(arms[mode]["exit_status"])]
                         for index, (mode, label) in enumerate(LABELS.items(), 1) if "trial" in arms[mode]]
    check(schedule == expected_schedule, "The executed live schedule does not match the resulting statuses")
    statuses = dict(line.split("=") for line in (results / "live_driver.status.txt").read_text().splitlines())
    check(statuses["benchmark_exit_status"] == schedule[-1][-1]
          and all(statuses[f"{check_name}_exit_status"] == "0" for check_name in ("restoration", "postflight", "control")),
          f"Pi driver restoration, postflight or preservation failed: {statuses}")
    check((results / "supervisor.status.txt").read_text().strip() == f"exit_status={int(schedule[-1][-1] != '0')}",
          "Pi supervisor status disagrees with the live schedule")
    baseline_results = baseline.parent
    before, after = (results / f"depth_{stage}.json" for stage in ("before", "after"))
    check(before.read_bytes() == after.read_bytes() == (baseline_results / "depth_after.json").read_bytes(),
          "The independent four-block depth test differs from the saved baseline")
    check(read_json(results / "radio_state_restored.json")["matches_preflight"],
          "Radio settings differ after restoration")
    preservation = "preservation_before.json"
    check((results / preservation).read_bytes() == (baseline_results / preservation).read_bytes()
          and read_json(results / "preservation_after.json")["matches_before"],
          "Protected inputs or host settings changed")
    return dict(mirrored_hashes_verified=len(hashes), schedule=schedule, driver_status=statuses,
                depth_and_static_radio_settings_restored=True, protected_inputs_preserved=True)


def gc_boundaries(run, probe, mode):
    warmup, measured = read_json(run / "windows.json")
    for window in (warmup, measured):
        saved = probe[window["epoch"]]
        check(all(saved[key] == window[key] for key in ("start_ns", "drained_ns", "clock_closed_ns", "completed"))
              and window["drained_ns"] <= saved["closed_ns"], f"Wrong {window['epoch']} boundary")
    check(probe["run_succeeded"] and warmup["completed"] == WARMUP, "Adapter did not verify warmup and success")
    before, start, end, cleanup = (probe[key] for key in (
        "before_collect", "before_measured", "after_measured", "after_cleanup",
    ))
    normal = probe["normalization"]
    check(probe["warmup"]["closed_ns"] <= before["at_ns"] <= normal["start_ns"] < normal["stop_ns"]
          <= start["at_ns"] <= probe["attached_ns"] <= measured["start_ns"] < measured["end_ns"]
          <= measured["drained_ns"] <= probe["measured"]["closed_ns"] <= probe["detached_ns"]
          <= end["at_ns"] <= cleanup["at_ns"], "GC normalization, probe or cleanup crossed an epoch")
    check(all(state["enabled"] and state["threshold"] == before["threshold"]
              for state in (before, start, end, cleanup)), "Automatic GC settings changed")
    footprints = [state["memory_kib"] for state in (before, start, end, cleanup)]
    check(all(0 < sample["RssAnon"] <= sample["VmRSS"] <= sample["VmHWM"] for sample in footprints)
          and all(a["VmHWM"] <= b["VmHWM"] for a, b in pairwise(footprints)), "Incorrect GC boundary RSS snapshots")
    check(before["freeze_count"] == cleanup["freeze_count"] == 0, "Unexpected initial or final frozen objects")
    freeze, unfreeze = probe["freeze"], probe["unfreeze"]
    if mode == "freeze":
        check(normal["stop_ns"] <= freeze["start_ns"] < freeze["stop_ns"] <= start["at_ns"]
              and end["at_ns"] <= unfreeze["start_ns"] < unfreeze["stop_ns"] <= cleanup["at_ns"],
              "Freeze or unfreeze crossed the measured epoch")
        check(0 < end["freeze_count"] <= start["freeze_count"],
              "Frozen population did not persist through measured drain")
    else:
        check(freeze is None and unfreeze is None and start["freeze_count"] == end["freeze_count"] == 0,
              "Collect-only control used frozen objects")
    return measured


def generations(summary, probe):
    check(probe["clock"] == "time.monotonic_ns" and probe["thread_clock"] == "time.thread_time_ns"
          and probe["main_native_tid"] == summary["oneblock_trial"]["pid"], "Wrong GC trace clock or PID")
    trace = probe["generation2"]
    check(trace["started"] <= trace["capacity"], "Generation-2 callback buffer overflowed")
    normal = probe["normalization"]
    before, start, end = (probe[key] for key in ("before_collect", "before_measured", "after_measured"))
    first, last = before["stats"][2], start["stats"][2]
    normal_delta = {key: last[key] - first[key] for key in first}
    check(normal_delta["collections"] == 1 and normal["collected"] == normal_delta["collected"]
          + normal_delta["uncollectable"], "The explicit generation-2 normalization is missing from CPython counts")
    records, changes = gc_intervals({**probe, **trace, "before": start, "after": end})
    check(all(0 <= row["collector_thread_cpu_ms"] <= row["duration_ms"] + 0.01 for row in records),
          "Invalid GC collector thread CPU time")
    return records, dict(callbacks_during_attachment=len(records), stats_delta_during_attachment=changes,
                         frozen_objects_before_scoring=probe["before_measured"]["freeze_count"],
                         frozen_objects_after_drain=probe["after_measured"]["freeze_count"],
                         normalization=normal | {"stats_delta": normal_delta,
                                                 "wall_ms": (normal["stop_ns"] - normal["start_ns"]) / NS_PER_MS},
                         freeze=probe["freeze"], unfreeze=probe["unfreeze"])


def gc_correlations(records, measured, intervals, trims, misses, gaps):
    start, end, drained = (measured[key] for key in ("start_ns", "end_ns", "drained_ns"))
    active = [row for row in records if row["stop_ns"] > start and row["start_ns"] < drained]
    markers = {
        "trim_policy": [dict(start_ns=row["policy_start_ns"], stop_ns=row["policy_end_ns"],
                             completed_pairs=row["completed_pairs"]) for row in trims],
        "malloc_trim": [dict(start_ns=row["trim_begin_ns"], stop_ns=row["trim_end_ns"],
                             completed_pairs=row["completed_pairs"]) for row in trims],
    }
    pauses = []
    for row in active:
        due = [miss["tick"] for miss in misses if row["start_ns"] <= miss["due_ns"] < row["stop_ns"]]
        decisions = [miss["tick"] for miss in misses if row["start_ns"] <= miss["outcome_ns"] < row["stop_ns"]]
        clock_overlap = overlap_ns({"start_ns": start, "stop_ns": end}, row)
        stages = {stage: [interval_timing(span, [row]) for span in spans if overlap_ns(span, row)]
                  for stage, spans in (intervals | markers).items()}
        pauses.append(dict(row, start_elapsed_s=(row["start_ns"] - start) / 1e9,
                           intersecting_scored_clock_ms=clock_overlap / NS_PER_MS,
                           missed_ticks_due_inside=due, missed_outcomes_inside=decisions,
                           stage_overlaps=stages))
    for miss in misses:
        miss["gen2_start_ns_overlapping_due"] = [row["start_ns"] for row in active
                                                 if row["start_ns"] <= miss["due_ns"] < row["stop_ns"]]
        miss["gen2_start_ns_overlapping_outcome"] = [row["start_ns"] for row in active
                                                     if row["start_ns"] <= miss["outcome_ns"] < row["stop_ns"]]
    for gap in gaps:
        gap["gen2_overlap_ms"] = sum(overlap_ns(gap, row) for row in active) / NS_PER_MS
    return dict(callbacks_intersecting_scored_clock=sum(bool(row["intersecting_scored_clock_ms"]) for row in pauses),
                callbacks_intersecting_scoring_or_drain=len(pauses),
                scored_generation2_pause_ms=percentiles((row["duration_ms"] for row in pauses
                                                        if row["intersecting_scored_clock_ms"])),
                attachment_only=[row for row in records if row not in active],
                pauses=pauses)


def memory(run, summary, samples, trims):
    start = summary["measured_window"]["start_ns"]
    with sidecar(run, ".monitor.tsv").open() as source:
        all_samples = list(csv.DictReader(source, delimiter="\t"))
    pid = str(summary["oneblock_trial"]["pid"])

    def observation(row):
        main = dict(pair.split(":", 1) for pair in row["pid_rss_kib"].split(","))
        return dict(elapsed_s=(int(row["monotonic_ns"]) - start) / 1e9,
                    process_rss_mib=int(main[pid]) / KIB_PER_MIB,
                    process_tree_rss_mib=int(row["rss_sum_kib"]) / KIB_PER_MIB,
                    available_mib=int(row["mem_available_kib"]) / KIB_PER_MIB)

    scored = list(map(observation, samples))
    check(len(scored) >= 2 and len(trims) >= 2, f"{run.name}: missing measured memory or trim evidence")
    by_minute = defaultdict(list)
    for row in scored:
        by_minute[int(row["elapsed_s"] // 60)].append(row)
    post_trim = [dict(elapsed_s=(row["policy_end_ns"] - start) / 1e9,
                      completed_pairs=row["completed_pairs"], anon_mib=row["rss_anon_after_kib"] / KIB_PER_MIB)
                 for row in trims]
    first_trim, last_trim = post_trim[0], post_trim[-1]
    displacement = last_trim["anon_mib"] - first_trim["anon_mib"]
    return dict(scored_monitor_samples=len(scored), first_scored_sample=scored[0], last_scored_sample=scored[-1],
                minimum_available_scored=min(scored, key=lambda row: row["available_mib"]),
                minimum_available_whole_watchdog_mib=min(int(row["mem_available_kib"]) for row in all_samples)
                / KIB_PER_MIB,
                process_high_water_rusage_mib=summary["peak_rss_kib"] / KIB_PER_MIB,
                highest_sampled_tree_rss_scored_mib=max(row["process_tree_rss_mib"] for row in scored),
                first_post_trim=first_trim, last_post_trim=last_trim, post_trim_drift_mib=displacement,
                post_trim_drift_mib_per_minute=displacement * 60 / (last_trim["elapsed_s"] - first_trim["elapsed_s"]),
                min_post_trim_anon_mib=min(row["anon_mib"] for row in post_trim),
                max_post_trim_anon_mib=max(row["anon_mib"] for row in post_trim),
                by_minute=[dict(minute=minute, samples=len(rows),
                                process_rss_mib=percentiles(row["process_rss_mib"] for row in rows),
                                available_mib=percentiles(row["available_mib"] for row in rows))
                           for minute, rows in sorted(by_minute.items())],
                post_trim=post_trim)


def full_arm(run, mode=None):
    qualified = verify_trial(run, TICKS, WARMUP, record=False, require_release=True)
    summary, slots, frames, intervals, samples = read_run(run, TICKS)
    measured = summary["measured_window"]
    check(qualified["measured_observed_pf_updates"] == qualified["distinct_pairs_with_forward_and_pf_estimate"],
          "A successful pair has no PF update")
    sources = [summary["oneblock_trial"], read_json(run / "live_admission.json")["oneblock_trial"]]
    trims = []
    with (run / "lifecycle.jsonl").open() as source:
        for row in map(json.loads, source):
            if row["event"] == "run_start":
                sources.append(row)
            elif row["event"] == "allocator_trim":
                trims.append(row)
    check(len(sources) == 3 and all(item["collector_mode"] == "owned-iq" and item["collector_sha256"] == COLLECTOR_HASH
                                    for item in sources), "Owned-IQ collector identity differs")
    check(all(row["result"] in (0, 1) and row["trim_end_ns"] - row["trim_begin_ns"] == row["trim_ns"]
              for row in trims), "Native malloc_trim failed or has inconsistent timestamps")
    allocator = trim_effects(run)
    check(allocator["trim_interval_completed_pairs"] == 64, "The allocator trim cadence changed")
    allocator["anon_delta_across_trim_mib"] = percentiles(
        (row["rss_anon_after_kib"] - row["rss_anon_before_kib"] for row in trims), KIB_PER_MIB,
    )
    missing = allocator["missed_ticks"]
    check(len(slots) == TICKS and all(a["due_ns"] + PERIOD_NS == b["due_ns"] for a, b in pairwise(slots))
          and len(missing) == TICKS - len(frames), "Measured opportunity or miss count disagrees")
    gaps = [dict(from_tick=a["admission_tick"], to_tick=b["admission_tick"], gap_ms=(b["finish_ns"] - a["finish_ns"])
                 / NS_PER_MS, start_ns=a["finish_ns"], stop_ns=b["finish_ns"])
            for a, b in sorted(pairwise(frames), key=lambda pair: pair[1]["finish_ns"] - pair[0]["finish_ns"],
                               reverse=True)[:10]]
    if mode is None:
        gc_result = {"policy": "historical default", "timed_generation2_trace": False}
    else:
        probe = read_json(run / "gc_freeze.json")
        check(probe["mode"] == mode, "Recorded GC policy disagrees with launch")
        check(gc_boundaries(run, probe, mode) == measured, "Measured summaries disagree")
        records, gc_result = generations(summary, probe)
        gc_result.update(gc_correlations(records, measured, intervals, trims, missing, gaps))
        gc_result["boundaries"] = {key: probe[key] for key in (
            "warmup", "measured", "before_collect", "before_measured", "after_measured", "after_cleanup",
        )}
        gc_result["timed_generation2_trace"] = True
    memory_result = memory(run, summary, samples, trims)
    if mode is not None:
        memory_result["gc_boundary_memory_mib"] = {
            key: {name: value / KIB_PER_MIB for name, value in probe[key]["memory_kib"].items()}
            for key in ("before_collect", "before_measured", "after_measured", "after_cleanup")
        }
    return dict(status="completed", trial=run.name, offered=TICKS, warmup_pairs=WARMUP,
                process_pid=summary["oneblock_trial"]["pid"], session_id=summary["oneblock_trial"]["session_id"],
                scored_seconds=qualified["measured_seconds"],
                admitted=qualified["admitted"], estimates=len(frames),
                pf_updates=qualified["measured_observed_pf_updates"],
                all_admissions_reached_pf=qualified["admitted"] == len(frames),
                expired_after_capture=qualified["expired_after_capture"],
                full_4hz_30_minute_cadence=qualified["full_4hz_30_minute_cadence"],
                window_hz=qualified["output_hz_per_window"], errors=qualified["errors"],
                outcomes=qualified["outcomes"], missed_ticks=missing, output_gaps_ms=qualified["output_gap_ms"],
                largest_output_gaps=gaps, tick_to_estimate_ms=qualified["tick_to_bearing_ms"],
                estimates_over_250ms=qualified["estimates_over_250ms"],
                estimates_over_500ms=qualified["estimates_over_500ms"],
                estimates_during_drain=qualified["estimates_at_or_after_window_end"],
                max_forward_ms=qualified["forward_ms"]["max"], memory=memory_result,
                host=dict(temperature_c=qualified["monitor"]["temperature_c"],
                          temperature_c_at_start=summary["host_start"]["temperature_c"],
                          temperature_c_at_end=summary["host_end"]["temperature_c"],
                          active_throttle_samples=qualified["monitor"]["active_throttle_samples"],
                          cpu_avg_cores=qualified["monitor"]["cpu_avg_cores"]),
                allocator_trim={key: allocator[key] for key in (
                    "trim_interval_completed_pairs", "trim_calls", "trim_policy_ms", "malloc_trim_ms",
                    "rss_anon_before_mib", "rss_anon_after_mib", "anon_delta_across_trim_mib", "miss_due_during_trim_policy",
                    "miss_outcome_during_trim_policy",
                )}, gc=gc_result)


def plot_memory(result, output):
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D

    figure, (rss, available, anon) = plt.subplots(3, 1, sharex=True, figsize=(10.5, 7.3), layout="constrained")
    series = [("Prior default GC", "#666666", result["baseline"])]
    series.extend((label, color, result["arms"][mode]) for mode, label, color in (
        ("control", "Collect only", "#ac5a17"), ("freeze", "Collect + freeze", "#176589"),
    ) if result["arms"].get(mode, {}).get("status") == "completed")
    marked_gc = False
    for label, color, run in series:
        memory_stats = run["memory"]
        bins = memory_stats["by_minute"]
        times = [row["minute"] + 0.5 for row in bins]
        rss.plot(times, [row["process_rss_mib"]["p50"] for row in bins], color=color, label=label)
        rss.plot(times, [row["process_rss_mib"]["max"] for row in bins], color=color, linewidth=0.8, alpha=0.5)
        available.plot(times, [row["available_mib"]["min"] for row in bins], color=color)
        traces = memory_stats["post_trim"]
        anon.plot([row["elapsed_s"] / 60 for row in traces], [row["anon_mib"] for row in traces], color=color)
        for pause in run["gc"].get("pauses", []):
            if pause["intersecting_scored_clock_ms"]:
                rss.axvline(pause["start_elapsed_s"] / 60, color=color, linewidth=0.8, linestyle=":", alpha=0.7)
                marked_gc = True
    handles, labels = rss.get_legend_handles_labels()
    if marked_gc:
        handles.append(Line2D([], [], color="#777777", linestyle=":", linewidth=0.8))
        labels.append("Generation-2 collection")
    rss.legend(handles, labels, loc="best", frameon=False, ncols=len(handles))
    rss.set_title("Process RSS per minute (median and sampled peak)", loc="left")
    available.set_title("Minimum sampled host MemAvailable per minute", loc="left")
    available.axhline(640, color="#777777", linewidth=0.75, linestyle="--", label="Watchdog minimum (640 MiB)")
    available.legend(loc="lower right", frameon=False)
    anon.set_title("Process anonymous RSS after each allocator trim", loc="left")
    anon.set_xlabel("Minutes since scoring began")
    anon.set_xlim(0, 30)
    for axis in (rss, available, anon):
        axis.set_ylabel("MiB")
        axis.grid(axis="y", color="#e5e5e5")
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(output, dpi=150)
    plt.close(figure)


def measured_delta(control, freeze):
    memory_keys = ("process_high_water_rusage_mib", "highest_sampled_tree_rss_scored_mib", "post_trim_drift_mib")
    return dict(estimates=freeze["estimates"] - control["estimates"],
                output_gaps_ms={key: freeze["output_gaps_ms"][key] - control["output_gaps_ms"][key]
                                for key in ("p50", "p95", "p99", "max")},
                scored_gen2_callbacks=freeze["gc"]["callbacks_intersecting_scored_clock"]
                - control["gc"]["callbacks_intersecting_scored_clock"],
                memory_mib={**{key: freeze["memory"][key] - control["memory"][key] for key in memory_keys},
                            "minimum_available_scored": freeze["memory"]["minimum_available_scored"]["available_mib"]
                            - control["memory"]["minimum_available_scored"]["available_mib"],
                            "last_post_trim_anon": freeze["memory"]["last_post_trim"]["anon_mib"]
                            - control["memory"]["last_post_trim"]["anon_mib"]})


def partial_arm(run, status):
    result = {"status": "stopped", **stopped_trial(run, status, TICKS)}
    probe = run / "gc_freeze.json"
    if probe.is_file():
        data = read_json(probe)
        result["observed_gc_boundaries"] = {key: data[key] for key in (
            "warmup", "normalization", "freeze", "before_measured", "measured", "after_measured", "unfreeze",
        )}
        result["generation2_callbacks_written"] = len(data["generation2"]["records"])
    else:
        result["generation2_callbacks_written"] = None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--job", type=Path, default=Path(__file__).resolve().parents[1] / "evidence")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--only", choices=("baseline", *LABELS))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    result = {"baseline": full_arm(args.baseline), "arms": {}}
    configurations = {}
    for mode, label in LABELS.items():
        if args.only and mode != args.only:
            continue
        run = args.job / "results" / label
        status_path = sidecar(run, ".status.txt")
        if not status_path.exists():
            result["arms"][mode] = {"status": "no exit status in the mirror"}
            continue
        status = status_path.read_text().strip()
        if status != "exit_status=0":
            result["arms"][mode] = partial_arm(run, status)
            continue
        configurations[mode] = matching_configuration(run, args.baseline, mode)
        result["arms"][mode] = full_arm(run, mode)
        configurations[mode]["automatic_gc_threshold"] = (
            result["arms"][mode]["gc"]["boundaries"]["before_collect"]["threshold"]
        )
    if configurations.keys() == LABELS.keys():
        check(configurations["control"] == configurations["freeze"], "Arms differ beyond GC policy and output location")
        control, freeze = (result["arms"][mode] for mode in LABELS)
        check(control["process_pid"] != freeze["process_pid"] and control["session_id"] != freeze["session_id"]
              and control["gc"]["boundaries"]["measured"]["closed_ns"]
              < freeze["gc"]["boundaries"]["warmup"]["start_ns"], "The arms overlap or share a process")
        result["freeze_minus_collect_only"] = measured_delta(control, freeze)
    if not args.only and (args.job / "evidence.sha256").is_file():
        result["job"] = verify_job(args.job, args.baseline, result["arms"])
    result["verified_configurations"] = configurations
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if args.plot:
        plot_memory(result, args.plot)


if __name__ == "__main__":
    main()
