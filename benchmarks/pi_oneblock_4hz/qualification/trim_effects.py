"""Join trim intervals to missed ticks and the next eligible PF claims."""

import argparse
from collections import Counter
from itertools import pairwise
import json
from pathlib import Path

from verify import PERIOD_NS, check, optional_json_lines, percentiles


def trim_window(row):
    return row["policy_start_ns"], row["policy_end_ns"]


def overlap_ns(begin, end, trim):
    left, right = trim_window(trim)
    return max(0, min(end, right) - max(begin, left))


def time_from_policy_ns(moment, trim):
    start, end = trim_window(trim)
    return min(moment - start, 0) + max(moment - end, 0)


def trim_effects(run):
    frames = [row for row in optional_json_lines(run / "frames.jsonl")
              if row["epoch"] == "measured" and row["status"] == "ok"]
    slots = [row for row in optional_json_lines(run / "opportunities.jsonl") if row["epoch"] == "measured"]
    admissions = [row for row in optional_json_lines(run / "admission_events.jsonl") if row["epoch"] == "measured"]
    lifecycle = optional_json_lines(run / "lifecycle.jsonl")
    trims = sorted((row for row in lifecycle if row["event"] == "allocator_trim"), key=trim_window)
    run_start = next(row for row in lifecycle if row["event"] == "run_start")
    interval = run_start["allocator_trim_interval_completed_pairs"]
    check(interval > 0 and all(row["epoch"] == "measured" for row in trims), "Incorrect trim interval or epoch")
    check(all(a["policy_end_ns"] <= b["policy_start_ns"] for a, b in pairwise(trims)), "Trim intervals overlap")

    check([trim["completed_pairs"] for trim in trims] == list(range(interval, len(trims) * interval + 1, interval)),
          "Trim completions are out of order")
    status_path = run.with_name(run.name + ".status.txt")
    if status_path.exists() and status_path.read_text().strip() == "exit_status=0":
        windows = json.loads((run / "windows.json").read_text())
        measured = next(row for row in windows if row["epoch"] == "measured")
        declared = measured["allocator_trim"]
        check(len(trims) == len(frames) // interval == declared["calls"]
              and interval == declared["interval_completed_pairs"]
              and max((row["policy_ns"] for row in trims), default=0) == declared["max_policy_ns"],
              "Clean trial's trace and reported allocator cadence or timings differ")
    releases = {row["capture_id"]: row["at_ns"] for row in admissions if row["event"] == "processing_done"}
    holds = []
    for trim in trims:
        index = trim["completed_pairs"] - 1
        row = frames[index]
        start, end = trim_window(trim)
        released = releases[trim["capture_id"]]
        nxt = frames[index + 1] if index + 1 < len(frames) else None
        check(row["capture_id"] == trim["capture_id"] and row["frame"] == trim["frame"]
              and row["finish_ns"] <= released <= start <= trim["trim_begin_ns"] <= trim["trim_end_ns"] <= end
              and end == trim["at_ns"] and end - start == trim["policy_ns"], "Trim policy lineage differs")
        if nxt is not None:
            check(end <= nxt["claim_ns"], "Following PF claim preceded trim return")
            eligible = max(released, nxt["capture_ready_ns"])
            hold = overlap_ns(eligible, nxt["claim_ns"], trim)
            if hold:
                holds.append(dict(completed_pairs=trim["completed_pairs"], next_capture_id=nxt["capture_id"],
                                  overlapped_ready_wait_ms=hold / 1e6,
                                  total_wait_after_eligibility_ms=(nxt["claim_ns"] - eligible) / 1e6))

    expired = {row["capture_id"]: row for row in admissions if row["event"] == "ready_expired"}
    misses = []
    for slot in slots:
        outcome = slot["outcome"]
        if outcome == "deliberate_skip" or (outcome == "admitted" and slot["capture_id"] not in expired):
            continue
        if outcome == "admitted":
            outcome = "ready_expired"
        due_ns = slot["due_ns"]
        expiry = expired.get(slot["capture_id"])
        at_ns = expiry["at_ns"] if expiry else slot["decision_ns"]
        expiry_threshold = expiry["capture_ready_ns"] + PERIOD_NS if expiry else None
        nearest = min(trims, key=lambda trim: abs(time_from_policy_ns(at_ns, trim)), default=None)
        misses.append(dict(
            tick=slot["tick"], outcome=outcome, due_ns=due_ns, outcome_ns=at_ns,
            due_during_trim_policy=any(lo <= due_ns < hi for lo, hi in map(trim_window, trims)),
            outcome_during_trim_policy=any(lo <= at_ns < hi for lo, hi in map(trim_window, trims)),
            ready_expiry_threshold_during_trim_policy=any(lo <= expiry_threshold < hi for lo, hi in map(trim_window, trims))
            if expiry_threshold is not None else None,
            nearest_trim_after_completed_pairs=nearest["completed_pairs"] if nearest else None,
            outcome_ms_relative_to_nearest_trim=time_from_policy_ns(at_ns, nearest) / 1e6 if nearest else None,
        ))

    gaps = sorted(pairwise(frames), key=lambda pair: pair[1]["finish_ns"] - pair[0]["finish_ns"], reverse=True)[:10]
    top_gap_overlaps = [dict(from_tick=a["admission_tick"], to_tick=b["admission_tick"],
                             gap_ms=(b["finish_ns"] - a["finish_ns"]) / 1e6,
                             intersecting_trim_policy_ms=sum(overlap_ns(a["finish_ns"], b["finish_ns"], trim)
                                                             for trim in trims) / 1e6)
                        for a, b in gaps]
    return dict(
        trial=run.name, measured_offered=len(slots), completed=len(frames), trim_interval_completed_pairs=interval,
        trim_calls=len(trims), trim_policy_ms=percentiles((row["policy_ns"] for row in trims), 1e6),
        malloc_trim_ms=percentiles((row["trim_ns"] for row in trims), 1e6),
        rss_anon_before_mib=percentiles((row["rss_anon_before_kib"] for row in trims), 1024),
        rss_anon_after_mib=percentiles((row["rss_anon_after_kib"] for row in trims), 1024),
        first_trim_rss_anon_after_mib=trims[0]["rss_anon_after_kib"] / 1024 if trims else None,
        last_trim_rss_anon_after_mib=trims[-1]["rss_anon_after_kib"] / 1024 if trims else None,
        observed_outcome_counts=dict(sorted(Counter(row["outcome"] for row in slots).items())),
        eligible_claims_overlapping_trim=len(holds),
        max_ready_wait_overlapping_trim_ms=max((row["overlapped_ready_wait_ms"] for row in holds), default=0),
        claim_overlaps=holds,
        miss_due_during_trim_policy=sum(row["due_during_trim_policy"] for row in misses),
        miss_outcome_during_trim_policy=sum(row["outcome_during_trim_policy"] for row in misses),
        missed_ticks=misses, greatest_output_gaps=top_gap_overlaps,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(json.dumps(trim_effects(parser.parse_args().run), indent=2, allow_nan=False))
