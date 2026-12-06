"""Compare the matched recorded collect-only and freeze arms."""

import argparse
import gzip
import json
from pathlib import Path
from unittest.mock import patch

import verify_recorded as recorded


REFERENCE_COMMAND = "b6d143fad8d1ab98fd7b49e5be583ff11e7159adde0b1905a9e1633358ce9af9"
verify_frozen_gc = recorded.verify_gc
require = recorded.require


def verify_control_gc(name, run):
    if name != "freeze":
        verify_frozen_gc(name, run)
        return
    gc = run["gc"]
    require(gc["mode"] == "control" and gc["run_succeeded"] and gc["freeze"] is gc["unfreeze"] is None,
            "The matched control did not use the collect-only policy")
    warmup, measured = run["windows"]
    for window in (warmup, measured):
        saved = gc[window["epoch"]]
        require(all(window[key] == saved[key] for key in
                    ("start_ns", "drained_ns", "clock_closed_ns", "completed")),
                f"Collect-only GC evidence differs from the {window['epoch']} window")
    before, start, end, cleanup = (gc[key] for key in
                                   ("before_collect", "before_measured", "after_measured", "after_cleanup"))
    normal = gc["normalization"]
    require(warmup["drained_ns"] <= gc["warmup"]["closed_ns"] <= before["at_ns"] <= normal["start_ns"]
            < normal["stop_ns"] <= start["at_ns"] <= gc["attached_ns"] <= measured["start_ns"]
            <= run["frame"][recorded.WARMUP]["claim_ns"] < measured["drained_ns"]
            <= gc["measured"]["closed_ns"] <= gc["detached_ns"] <= end["at_ns"] <= cleanup["at_ns"],
            "Collect-only normalization did not follow warmup and precede measurement")
    require(run["auto_gc_enabled_at_exit"] and run["frozen_objects_at_exit"] == 0
            and all(state["enabled"] and state["freeze_count"] == 0 and state["threshold"] == before["threshold"]
                    for state in (before, start, end, cleanup)), "Collect-only changed automatic GC or froze objects")
    first, last = before["stats"][2], start["stats"][2]
    require(last["collections"] - first["collections"] == 1
            and normal["collected"] == last["collected"] - first["collected"]
            + last["uncollectable"] - first["uncollectable"], "One full CPython collection was not proved")

    event, = run["trim_events"]
    trim_frame = recorded.WARMUP + recorded.TRIM - 1
    release = run["completed"][trim_frame]
    require(measured["allocator_trim"]["interval_completed_pairs"] == recorded.TRIM
            and measured["allocator_trim"]["calls"] == 1
            and event["frame"] == release["frame"] == trim_frame
            and event["capture_id"] == release["capture_id"] and event["epoch"] == "measured"
            and event["completed_pairs"] == recorded.TRIM
            and release["at_ns"] <= event["policy_start_ns"] <= event["trim_begin_ns"] < event["trim_end_ns"]
            <= event["policy_end_ns"] == event["at_ns"] <= run["frame"][trim_frame + 1]["claim_ns"]
            and event["result"] in (0, 1), "Collect-only native trim did not run between measured pairs 64 and 65")


def verify(evidence, control):
    frozen = recorded.verify(evidence)
    identity = control["identity"]
    require(identity["mode"] == "control" and identity["runner_sha256"] == recorded.RECORDED_RUNNER
            and identity["wrapper_sha256"] == recorded.file_hash(Path(__file__).with_name("run_collect_only.py"))
            and identity["reference_command_sha256"] == REFERENCE_COMMAND,
            "The control did not use the audited runner and recorded freeze command")
    checked = control["preservation"]
    require(checked["before_sha256"] == checked["after_sha256"] and checked["exit_code"] == 0,
            "The collect-only process failed or a protected input changed")
    candidate = control["run"]
    reference = evidence["runs"]["freeze"]
    require(candidate["modes"] == reference["modes"]
            and candidate["gc"]["before_collect"]["threshold"] == reference["gc"]["before_collect"]["threshold"],
            "Collect-only and freeze settings differ")

    # Reuse the original verifier's full stage, source, sequencing, and alias checks.
    # The case remains named 'freeze' because that selects the owned-IQ path.
    with patch.object(recorded, "verify_gc", verify_control_gc):
        collected = recorded.verify(dict(evidence, runs=dict(evidence["runs"], freeze=candidate)))
    fields = ("frame", "archive_frame", "radio", "metadata", "features", "inputs", "heads",
              "north", "output", "pf", "array_aliases", "renderer_source_indices")
    for index, (left, right) in enumerate(zip(candidate["frame"], reference["frame"], strict=True)):
        for field in fields:
            require(left[field] == right[field], f"Collect-only and freeze differ at frame {index} in {field}")
    return dict(
        passed=True, exact_pairs=collected["original_rendered_features_and_model_pf_pairs"],
        warmup_pairs=collected["warmup_pairs"], measured_pairs=collected["measured_pairs"],
        post_trim_exact_pairs=collected["post_trim_exact_pairs"], exact_resampling_steps=collected["exact_resampling_steps"],
        exact_compared_fields=list(fields), recorded_runner_sha256=collected["recorded_runner_sha256"],
        archive_manifest_sha256=collected["archive_manifest_sha256"],
        generation2_collections_after_warmup=dict(collect_only=1, freeze=1),
        frozen_objects_before_measurement=dict(collect_only=0, freeze=frozen["frozen_objects_before_pairs"]),
        frozen_objects_after_drain=dict(collect_only=0, freeze=frozen["frozen_objects_after_drain"]),
        trim=dict(collect_only=collected["trim_event"], freeze=frozen["trim_event"]),
        preservation=checked, hardware_radio_contexts=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--runs", type=Path)
    inputs.add_argument("--control", type=Path)
    parser.add_argument("--save-control", type=Path)
    args = parser.parse_args()
    with gzip.open(args.reference, "rt") as stream:
        evidence = json.load(stream)
    if args.runs:
        run = args.runs / "freeze"
        control = dict(
            run=recorded.collect_case(run), identity=recorded.read(run / "collect_only.json"),
            preservation=dict(
                before_sha256=recorded.file_hash(args.runs / "protected_before.txt"),
                after_sha256=recorded.file_hash(args.runs / "protected_after.txt"),
                exit_code=int((args.runs / "collect_only.status").read_text()),
            ),
        )
    else:
        with gzip.open(args.control, "rt") as stream:
            control = json.load(stream)
    result = verify(evidence, control)
    if args.save_control:
        data = json.dumps(control, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        with args.save_control.open("xb") as stream:
            stream.write(gzip.compress(data, mtime=0))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
