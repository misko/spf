"""Align generation-2 GC callbacks, stage timings and admission on the Pi."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import pairwise
import json
from pathlib import Path
import sys


ONEBLOCK = Path(__file__).resolve().parent.parent / "pi_oneblock_4hz"
sys.path.insert(0, str(ONEBLOCK / "qualification"))
from verify import check, json_lines, percentiles, verify_trial


NS_PER_MS = 1_000_000
PERIOD_NS = 250_000_000


def read_run(path, ticks):
    summary = json.loads((path / "summary.json").read_text())
    start = summary["measured_window"]["start_ns"]
    opportunities = [row for row in json_lines(path / "opportunities.jsonl")
                     if row["epoch"] == "measured" and row["tick"] < ticks]
    frames = [row for row in json_lines(path / "frames.jsonl")
              if not row["warmup"] and row["admission_tick"] < ticks]
    frames_by_capture = {row["capture_id"]: row for row in frames}
    intervals = defaultdict(list)
    starts = {}
    with (path / "lifecycle.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if row["event"] not in {"read_begin", "read_end"}:
                continue
            if row["epoch"] != "measured" or row["tick"] >= ticks:
                continue
            key = row["capture_id"], row["receiver"]
            if row["event"] == "read_begin":
                starts[key] = row
                continue
            begin = starts.pop(key)
            check(begin["native_tid"] == row["native_tid"], "Native read changed threads")
            frame = frames_by_capture.get(row["capture_id"], {})
            stage = f"radio{row['receiver']}_read"
            intervals[stage].append({"capture_id": key[0], "frame": frame.get("frame"),
                                     "tick": row["tick"], "native_tid": row["native_tid"],
                                     "start_ns": begin["at_ns"], "stop_ns": row["at_ns"]})
    check(not starts, "Unpaired native read begin")
    for frame in frames:
        for stage, begin, end in (
            ("render", "render_start_ns", "pair_ready_ns"),
            ("forward", "nn_start_ns", "forward_done_ns"),
            ("pf_and_checks", "wrapper_done_ns", "finish_ns"),
            ("tick_to_estimate", "due_ns", "finish_ns"),
        ):
            intervals[stage].append({"capture_id": frame["capture_id"], "frame": frame["frame"],
                                     "tick": frame["admission_tick"], "native_tid": summary["oneblock_trial"]["pid"],
                                     "start_ns": frame[begin], "stop_ns": frame[end]})
    monitor = path.with_name(path.name + ".monitor.tsv")
    with monitor.open() as source:
        samples = [row for row in csv.DictReader(source, delimiter="\t")
                   if start <= int(row["monotonic_ns"]) < start + ticks * PERIOD_NS]
    check(len(opportunities) == ticks and len(samples) >= 2, "Incomplete measured prefix")
    return summary, opportunities, frames, intervals, samples


def gc_intervals(probe):
    records = [dict(zip(probe["fields"], values, strict=True)) for values in probe["records"]]
    before, after = probe["before"], probe["after"]
    changes = [{key: last[key] - first[key] for key in first}
               for first, last in zip(before["stats"], after["stats"], strict=True)]
    check(probe["started"] == probe["stopped"] == len(records) == changes[2]["collections"],
          "GC callback count disagrees with CPython stats")
    check(before["enabled"] and after["enabled"] and before["threshold"] == after["threshold"],
          "GC configuration changed")
    check(all(left["stop_ns"] <= right["start_ns"] for left, right in pairwise(records)),
          "Collected generation-2 intervals overlap or are out of order")
    for row in records:
        check(probe["attached_ns"] <= row["start_ns"] < row["stop_ns"] <= probe["detached_ns"]
              and row["native_tid"] == row["stop_native_tid"], "Invalid callback interval")
        row["duration_ms"] = (row["stop_ns"] - row["start_ns"]) / NS_PER_MS
        row["collector_thread_cpu_ms"] = (row["stop_thread_cpu_ns"] - row["start_thread_cpu_ns"]) / NS_PER_MS
    check(sum(row["collected"] for row in records) == changes[2]["collected"], "Generation-2 object count disagrees")
    check(sum(row["uncollectable"] for row in records) == changes[2]["uncollectable"],
          "Generation-2 uncollectable count disagrees")
    return records, changes


def overlap_ns(interval, gc_record):
    return max(0, min(interval["stop_ns"], gc_record["stop_ns"]) - max(interval["start_ns"], gc_record["start_ns"]))


def interval_timing(row, records):
    elapsed_ns = row["stop_ns"] - row["start_ns"]
    overlap = sum(overlap_ns(row, record) for record in records)
    return dict(row, elapsed_ms=elapsed_ns / NS_PER_MS, overlap_ms=overlap / NS_PER_MS,
                outside_gc_ms=(elapsed_ns - overlap) / NS_PER_MS)


def run_metrics(summary, opportunities, frames, intervals, samples, records):
    count = Counter(row["outcome"] for row in opportunities)
    start = summary["measured_window"]["start_ns"]
    assessed = {}
    for stage, times in intervals.items():
        assessed[stage] = [interval_timing(row, records) for row in times]
    return dict(
        opportunities=len(opportunities), counts=count, completed=len(frames),
        estimates_after_prefix=sum(row["finish_ns"] >= start + len(opportunities) * PERIOD_NS for row in frames),
        estimates_over_500_ms=sum(row["finish_ns"] - row["due_ns"] > 2 * PERIOD_NS for row in frames),
        output_hz=len(frames) * 1e9 / (len(opportunities) * PERIOD_NS),
        output_gap_ms=percentiles((b["finish_ns"] - a["finish_ns"] for a, b in pairwise(frames)), NS_PER_MS),
        misses=[dict(row, due_from_start_ms=(row["due_ns"] - start) / NS_PER_MS,
                     decision_after_due_ms=(row["decision_ns"] - row["due_ns"]) / NS_PER_MS,
                     gc_overlapping_due_ns=[record["start_ns"] for record in records
                                           if record["start_ns"] <= row["due_ns"] < record["stop_ns"]],
                     gc_overlapping_decision_ns=[record["start_ns"] for record in records
                                                if record["start_ns"] <= row["decision_ns"] < record["stop_ns"]])
                for row in opportunities if row["outcome"] != "admitted"],
        monitor=dict(samples=len(samples), rss_mib=percentiles((int(row["rss_sum_kib"]) for row in samples), 1024),
                     temperature_c=percentiles((int(row["temp_milli_c"]) for row in samples), 1000),
                     throttle_codes=sorted({row["throttled"] for row in samples})),
        stages={stage: dict(elapsed_ms=percentiles(row["elapsed_ms"] for row in times),
                            no_gc_intersection_ms=percentiles(row["elapsed_ms"] for row in times if not row["overlap_ms"]),
                            intersecting_gc_count=sum(bool(row["overlap_ms"]) for row in times),
                            largest=sorted(times, key=lambda row: row["elapsed_ms"], reverse=True)[:3],
                            frame_1313_context=[row for row in times
                                                if row["frame"] is not None and 1312 <= row["frame"] <= 1315])
                for stage, times in assessed.items()},
    )


def analyze(profile_path, control_path, ticks):
    verified = verify_trial(profile_path, ticks, 8, False, True)
    probe = json.loads((profile_path / "generation2.json").read_text())
    records, changes = gc_intervals(probe)
    profile = read_run(profile_path, ticks)
    control = read_run(control_path, ticks)
    profile_summary, _, _, profile_intervals, _ = profile
    control_summary = control[0]
    for key in ("nice", "cpu_affinity", "numba_threads", "numba_threading_layer", "torch_threads",
                "torch_interop_threads", "verified_input_sha256", "resolved_spf_init"):
        check(profile_summary[key] == control_summary[key], f"Control and profile differ in {key}")
    check(probe["main_native_tid"] == profile_summary["oneblock_trial"]["pid"], "Probe process ID differs")
    window = profile_summary["measured_window"]
    measured = [row for row in records if row["start_ns"] < window["end_ns"] and row["stop_ns"] > window["start_ns"]]
    focus = [dict(
        row, start_from_measured_ms=(row["start_ns"] - window["start_ns"]) / NS_PER_MS,
        stage_intersections={stage: [interval_timing(interval, [row]) for interval in times
                                    if overlap_ns(interval, row)] for stage, times in profile_intervals.items()},
    ) for row in measured]
    return dict(profile_verified=verified, gc_stats_delta=changes, gc_measured_overlaps=focus,
                gc_startup_or_teardown=[row for row in records if row not in measured],
                profile=run_metrics(*profile, records), control_equal_tick_prefix=run_metrics(*control, []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    parser.add_argument("--control", type=Path,
                        default=ONEBLOCK / "results" / "live_qualification_trim_quiet")
    parser.add_argument("--ticks", type=int, default=1900)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.profile, args.control, args.ticks)
    with args.out.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
