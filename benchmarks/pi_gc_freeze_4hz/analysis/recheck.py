"""Check timing, memory and GC correlations from a projection of the raw Pi mirror."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import pairwise
import json
from pathlib import Path

from verify_gc_soaks import (
    BASELINE, LABELS, NS_PER_MS, PERIOD_NS, TICKS, check, gc_boundaries, generations,
    overlap_ns, percentiles, plot_memory, read_json,
)


BENCHMARK = Path(__file__).resolve().parents[1]
EVIDENCE = BENCHMARK / "evidence"
PROJECTION = EVIDENCE / "projection"


def read_rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def export(run, destination):
    summary = read_json(run / "summary.json")
    start = summary["measured_window"]["start_ns"]
    frames = {row["admission_tick"]: row for row in read_rows(run / "frames.jsonl")
              if row["epoch"] == "measured" and row["status"] == "ok"}
    timeline = []
    for slot in read_rows(run / "opportunities.jsonl"):
        if slot["epoch"] != "measured":
            continue
        tick = slot["tick"]
        frame = frames.get(tick)
        timing = None
        if frame is not None:
            check(frame["due_ns"] == slot["due_ns"], f"Frame due time differs at tick {tick}")
            timing = {key: frame[key] - start for key in ("nn_start_ns", "forward_done_ns", "finish_ns")}
        timeline.append(dict(tick=tick, outcome=slot["outcome"], due_ns=slot["due_ns"] - start,
                             decision_ns=slot["decision_ns"] - start,
                             frame=frame["frame"] if frame is not None else None, timing=timing))

    trims, updates = [], set()
    for row in read_rows(run / "lifecycle.jsonl"):
        if row["epoch"] != "measured":
            continue
        if row["event"] == "allocator_trim":
            trims.append(dict(at_ns=row["policy_end_ns"] - start,
                              completed_pairs=row["completed_pairs"], anon_kib=row["rss_anon_after_kib"]))
        elif row["event"] == "pf_update":
            check(row["tick"] not in updates, "Duplicate measured PF update")
            updates.add(row["tick"])
    check(updates == frames.keys(), "PF updates do not match measured frames")

    monitor = []
    pid = str(summary["oneblock_trial"]["pid"])
    with run.with_name(run.name + ".monitor.tsv").open() as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            elapsed = int(row["monotonic_ns"]) - start
            rss = dict(pair.split(":", 1) for pair in row["pid_rss_kib"].split(",") if pair)
            monitor.append(dict(at_ns=elapsed, available_kib=int(row["mem_available_kib"]),
                                process_rss_kib=int(rss[pid]) if pid in rss else None,
                                tree_rss_kib=int(row["rss_sum_kib"]), temp_milli_c=int(row["temp_milli_c"]),
                                active_throttle=bool(int(row["throttled"].split("=")[1], 16) & 0xFFFF)))

    data = dict(timeline=timeline, monitor=monitor, trims=trims, pf_update_ticks=sorted(updates),
                peak_rss_kib=summary["peak_rss_kib"], host_start_c=summary["host_start"]["temperature_c"],
                host_end_c=summary["host_end"]["temperature_c"], measured_start_ns=start)
    with destination.open("xb") as stream:
        stream.write(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))


def memory_metrics(data, measured_monitor):
    kib_per_mib = 1024

    def sample(row):
        return dict(elapsed_s=row["at_ns"] / 1e9, process_rss_mib=row["process_rss_kib"] / kib_per_mib,
                    process_tree_rss_mib=row["tree_rss_kib"] / kib_per_mib, available_mib=row["available_kib"] / kib_per_mib)

    scored = list(map(sample, measured_monitor))
    by_minute = defaultdict(list)
    for row in scored:
        by_minute[int(row["elapsed_s"] // 60)].append(row)
    post_trim = [dict(elapsed_s=row["at_ns"] / 1e9, completed_pairs=row["completed_pairs"],
                      anon_mib=row["anon_kib"] / kib_per_mib) for row in data["trims"]]
    first, last = post_trim[0], post_trim[-1]
    return dict(scored_monitor_samples=len(scored), first_scored_sample=scored[0], last_scored_sample=scored[-1],
                minimum_available_scored=min(scored, key=lambda row: row["available_mib"]),
                minimum_available_whole_watchdog_mib=min(row["available_kib"] for row in data["monitor"]) / kib_per_mib,
                process_high_water_rusage_mib=data["peak_rss_kib"] / kib_per_mib,
                highest_sampled_tree_rss_scored_mib=max(row["process_tree_rss_mib"] for row in scored),
                first_post_trim=first, last_post_trim=last, post_trim_drift_mib=last["anon_mib"] - first["anon_mib"],
                by_minute=[dict(minute=minute, samples=len(rows),
                                process_rss_mib=percentiles(row["process_rss_mib"] for row in rows),
                                available_mib=percentiles(row["available_mib"] for row in rows))
                           for minute, rows in sorted(by_minute.items())],
                post_trim=post_trim)


def gc_metrics(run, mode, data, frames, gaps):
    if mode == "baseline":
        return {}
    probe = read_json(run / "gc_freeze.json")
    measured = gc_boundaries(run, probe, mode)
    records, policy = generations({"oneblock_trial": {"pid": probe["main_native_tid"]}}, probe)
    start = data["measured_start_ns"]
    check(start == measured["start_ns"], "Projection timestamps differ from the measured window")
    pauses = []
    for row in records:
        interval = {key: row[key] - start for key in ("start_ns", "stop_ns")}
        clock = dict(start_ns=0, stop_ns=TICKS * PERIOD_NS)
        if not overlap_ns(interval, clock):
            continue
        forwards = []
        for frame in frames:
            timing = frame["timing"]
            forward = dict(start_ns=timing["nn_start_ns"], stop_ns=timing["forward_done_ns"])
            if overlap_ns(interval, forward):
                forwards.append(dict(frame=frame["frame"], elapsed_ms=(forward["stop_ns"] - forward["start_ns"]) / NS_PER_MS))
        pauses.append(dict(start_elapsed_s=interval["start_ns"] / 1e9,
                           intersecting_scored_clock_ms=overlap_ns(interval, clock) / NS_PER_MS,
                           duration_ms=row["duration_ms"], collected=row["collected"],
                           worst_gap_overlap_ms=overlap_ns(interval, gaps[0]) / NS_PER_MS,
                           missed_ticks_due_inside=[slot["tick"] for slot in data["timeline"]
                                                    if slot["outcome"] != "admitted"
                                                    and interval["start_ns"] <= slot["due_ns"] < interval["stop_ns"]],
                           forwards=forwards))
    return dict(normalization=policy["normalization"], freeze=policy["freeze"],
                frozen_objects_before_scoring=policy["frozen_objects_before_scoring"],
                frozen_objects_after_drain=policy["frozen_objects_after_drain"], pauses=pauses)


def reconstruct(mode, run, projection):
    with gzip.open(projection, "rt") as stream:
        data = json.load(stream)
    slots = data["timeline"]
    frames = [row for row in slots if row["timing"] is not None]
    finishes = [row["timing"]["finish_ns"] for row in frames]
    end = TICKS * PERIOD_NS
    check([row["tick"] for row in slots] == list(range(TICKS))
          and [row["due_ns"] for row in slots] == list(range(0, end, PERIOD_NS)),
          "Projection is missing scheduled opportunities")
    check(all((row["outcome"] == "admitted") == (row["timing"] is not None) for row in slots)
          and [row["tick"] for row in frames] == data["pf_update_ticks"]
          and all(a < b for a, b in pairwise(finishes)), "Admission, completion or PF-update mismatch")
    check([row["completed_pairs"] for row in data["trims"]] == list(range(64, len(frames) + 1, 64)),
          "Allocator trim cadence differs")
    latencies = [row["timing"]["finish_ns"] - row["due_ns"] for row in frames]
    gaps = sorted((dict(start_ns=a, stop_ns=b) for a, b in pairwise(finishes)),
                  key=lambda gap: gap["stop_ns"] - gap["start_ns"], reverse=True)
    measured_monitor = [row for row in data["monitor"] if 0 <= row["at_ns"] < end]
    return dict(status="completed", offered=len(slots), admitted=len(frames), estimates=len(frames),
                pf_updates=len(data["pf_update_ticks"]), outcomes=Counter(row["outcome"] for row in slots),
                estimates_during_drain=sum(finish >= end for finish in finishes),
                estimates_over_250ms=sum(latency > PERIOD_NS for latency in latencies),
                estimates_over_500ms=sum(latency > 2 * PERIOD_NS for latency in latencies),
                output_gaps_ms=percentiles((gap["stop_ns"] - gap["start_ns"] for gap in gaps), NS_PER_MS),
                tick_to_estimate_ms=percentiles(latencies, NS_PER_MS),
                memory=memory_metrics(data, measured_monitor), gc=gc_metrics(run, mode, data, frames, gaps),
                host=dict(temperature_c=percentiles(row["temp_milli_c"] / 1000 for row in measured_monitor),
                          temperature_c_at_start=data["host_start_c"], temperature_c_at_end=data["host_end_c"],
                          active_throttle_samples=sum(row["active_throttle"] for row in measured_monitor)),
                allocator_trim=dict(trim_calls=len(data["trims"])))


def verify(actual, reference):
    for key, value in actual.items():
        if key != "gc":
            if isinstance(value, dict) and type(value) is dict:
                verify(value, reference[key])
            elif key != "outcomes":
                check(value == reference[key], f"Saved comparison differs for {key}: {value} != {reference[key]}")
            else:
                check(value == {outcome: count for outcome, count in reference["outcomes"].items() if count},
                      "Saved comparison differs for opportunity outcomes")
    if actual.get("gc"):
        expected = reference["gc"]
        for key in ("normalization", "freeze", "frozen_objects_before_scoring", "frozen_objects_after_drain"):
            check(actual["gc"][key] == expected[key], f"Saved GC comparison differs for {key}")
        saved_pauses = [row for row in expected["pauses"] if row["intersecting_scored_clock_ms"]]
        for pause, saved in zip(actual["gc"]["pauses"], saved_pauses, strict=True):
            for key in ("start_elapsed_s", "intersecting_scored_clock_ms", "duration_ms", "collected", "missed_ticks_due_inside"):
                check(pause[key] == saved[key], f"Saved GC pause differs for {key}")
            forwards = [{key: row[key] for key in ("frame", "elapsed_ms")} for row in saved["stage_overlaps"]["forward"]]
            check(pause["forwards"] == forwards, "Saved forward overlap differs")
        check(sum(row["worst_gap_overlap_ms"] for row in actual["gc"]["pauses"]) ==
              reference["largest_output_gaps"][0]["gen2_overlap_ms"], "Saved worst gap overlap differs")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--job", type=Path, default=EVIDENCE, help="GC trial evidence directory")
    parser.add_argument("--baseline", type=Path, default=BASELINE, help="Historical baseline trial directory")
    parser.add_argument("--projection", type=Path, default=PROJECTION)
    parser.add_argument("--export", action="store_true", help="Write projections from raw mirrored evidence")
    parser.add_argument("--comparison", type=Path, default=BENCHMARK / "analysis/comparison.json")
    parser.add_argument("--plot", type=Path, help="Regenerate the memory plot with Matplotlib")
    args = parser.parse_args()

    runs = {"baseline": args.baseline} | {mode: args.job / "results" / label for mode, label in LABELS.items()}
    if args.export:
        args.projection.mkdir(parents=True, exist_ok=True)
        for mode, run in runs.items():
            export(run, args.projection / f"{mode}.json.gz")
        return
    results = {mode: reconstruct(mode, run, args.projection / f"{mode}.json.gz") for mode, run in runs.items()}
    reference = read_json(args.comparison)
    verify(results["baseline"], reference["baseline"])
    for mode in LABELS:
        verify(results[mode], reference["arms"][mode])
    if args.plot:
        plot_memory(dict(baseline=results["baseline"], arms={mode: results[mode] for mode in LABELS}), args.plot)
    for mode, result in results.items():
        print(f"{mode}: {result['estimates']}/{result['offered']} estimates, "
              f"worst gap {result['output_gaps_ms']['max']:.1f} ms, "
              f"peak RSS {result['memory']['process_high_water_rusage_mib']:.1f} MiB, "
              f"post-trim RSS growth {result['memory']['post_trim_drift_mib']:.1f} MiB")


if __name__ == "__main__":
    main()
