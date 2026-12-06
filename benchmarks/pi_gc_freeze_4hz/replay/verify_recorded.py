"""Recompute exact-output parity from the mirrored runs or portable evidence."""

import argparse
import gzip
from hashlib import file_digest, sha256
import json
from pathlib import Path
from struct import pack


CASES = ("original", "stock", "freeze")
WARMUP = 8
MEASURED = 72
TRIM = 64
ARCHIVE = "859791282aee8ae110c0c17927ec4a7924ba97402f585f912be5feebd29128c2"
OLD_FRAMES = "a3e64a41161b50aa7a0e4c754b1ec5b1a53009b0b6860267ddd5117b6e192dba"
RECORDED_RUNNER = "86848fa9e46d9eb0f313f87e7aab5381be697dafaf0d6a0e17f9ad3c829cfdd8"
INPUT_IDENTITIES = {
    "input/capture.yaml": "92fcd62fcbb6f4f1ae9ef88936358b1c8979909a934529d90dd1f04c45151b72",
    "model/config.yml": "c15bb160218b80c73a653cc7852e578006353a8f770b907e94c0e20b9c15515f",
    "model/checkpoint_e1_s100000.pth": "8cc9e0e398ee3cc1f01202e27888ba0ef8be684ac8d079e94983186d99c31564",
    "component/gc-adapter": "18ef288d2d417844bce03a25b7e92e5007e97a40fc03a9b7a820ad568fd40bf6",
    "component/collector": "8cdad708d862e97ebf0675c167d9904472dfca2e55d04d2f5a2f9e27104730f4",
    "component/trim": "48a2f0ffef174f0bc4d70dbc00731ab5f01411b42dd14f8781005a8a91745a3d",
}
OMISSIONS = {"avg_phase_diff", "iq_power_dbfs"}
SOURCE = ("source_index", "source_timestamp_s", "iq_sha256", "rssis", "gains", "hardware_sample_time_valid")
PF = ("observation", "ancestors", "particles", "weights", "mean", "variance", "torch_rng", "numpy_rng")
OUTPUT = ("single_likelihoods", "paired_likelihoods", "mean", "variance")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def stable_hash(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def primary(row):
    return dict(frame=row["frame"], warmup=row["warmup"],
                radio=[{name: radio[name] for name in SOURCE} for radio in row["radios"]],
                output={name: stable_hash(row[name]) for name in OUTPUT})


def collect_case(path):
    audit = read(path / "audit.json")
    for name, expected in audit["files"].items():
        require(file_hash(path / name) == expected, f"{path.name} corrupted {name}")
    summary = read(path / "summary.json")
    require(audit["case"] == path.name, f"Wrong run identity at {path}")
    positions = rows(path / "frames.jsonl")
    rendered = read(path / "rendered_fields.json")
    model = summary["audit_model_tensors"]
    trace = audit["pf_trace"]
    require(all(len(sequence) == len(positions)
                for sequence in [model, trace, *rendered, *audit["renderer_calls"]]),
            f"{path.name} lost audit rows")
    evidence = []
    for index, row in enumerate(positions):
        record = dict(primary(row), capture_id=row["capture_id"], archive_frame=[],
                      airborne_bytes=sum(radio["transport_iq_bytes"] for radio in row["radios"]),
                      claim_ns=row["claim_ns"], finish_ns=row["finish_ns"], status=row["status"],
                      metadata=[], features=[], array_aliases=[], renderer_source_indices=[])
        for ridx, radio in enumerate(row["radios"]):
            metadata = audit["raw_metadata"][ridx][str(radio["source_index"])]
            output = rendered[ridx][index]
            renderer_call = audit["renderer_calls"][ridx][index]
            record["archive_frame"].append(radio["archive_frame"])
            require(radio["complex64_bytes"] == 2 * 524_288 * 8, f"{path.name} cropped archived IQ")
            record["metadata"].append({kind: stable_hash(fields) for kind, fields in metadata.items()})
            record["features"].append(dict(regular=stable_hash(
                {key: value for key, value in output.items() if key not in OMISSIONS}),
                fields=sorted(output), omitted={key: output[key] for key in sorted(OMISSIONS)}))
            record["array_aliases"].append(renderer_call["shared_iq"])
            record["renderer_source_indices"].append(renderer_call["source_index"])
        inputs, heads = model[index]
        require({key: field[-1] for key, field in inputs.items()} == row["model_input_sha256"]
                and {key: field[-1] for key, field in heads.items()} == row["model_output_sha256"],
                f"{path.name} forward audit disagrees with stock trace at frame {index}")
        for name in ("mean", "variance"):
            raw = pack("<2d", *row[name])
            require(trace[index][name][1:3] == ["float64", [2]]
                    and trace[index][name][-1] == sha256(raw).hexdigest(),
                    f"{path.name} PF tensor and logged {name} disagree at frame {index}")
        paired = row["paired_likelihoods"][0]
        require(trace[index]["observation"][1:] == [
            "float32", [65], sha256(pack("<65f", *paired)).hexdigest(),
        ], f"{path.name} PF used another likelihood at frame {index}")
        evidence.append(dict(record, inputs=inputs, heads=heads, pf=trace[index],
                             north=row["north_likelihood_sha256"]))

    events = rows(path / "admission_events.jsonl")
    completions = [event for event in events if event["event"] == "processing_done"]
    modes = {key: summary[key] for key in (
        "architecture", "nice", "torch_version", "numpy_version", "numba_threads",
        "numba_threading_layer", "torch_threads", "torch_interop_threads", "cpu_affinity",
        "archive_manifest_sha256", "archive_fixture_pairs_preloaded", "samples_per_channel",
        "archive_bytes_per_pair", "record", "target_hz", "snapshot_stage", "estimated_transport_iq_bytes",
        "radio_contexts_opened", "audit_features", "counts", "forwards", "pf", "source_sha256",
    )}
    gc_path = path / "gc_freeze.json"
    first = [metadata[str(positions[0]["radios"][ridx]["source_index"])]
             for ridx, metadata in enumerate(audit["raw_metadata"])]
    return dict(
        modes=modes, host=audit["host"], python=audit["python"], runner_sha256=audit["runner_sha256"],
        input_schema=[{kind: sorted(fields) for kind, fields in value.items()} for value in first],
        frame=evidence, trim_events=audit["trim_events"], stock_boundaries=audit["stock_boundaries"],
        windows=read(path / "windows.json"),
        completed=[{key: row[key] for key in ("capture_id", "frame", "at_ns")} for row in completions],
        gc=read(gc_path) if gc_path.is_file() else None,
        auto_gc_enabled_at_exit=audit["auto_gc_enabled_at_exit"],
        frozen_objects_at_exit=audit["frozen_objects_at_exit"],
    )


def verify_gc(name, run):
    warmup, measured = run["windows"]
    require(run["auto_gc_enabled_at_exit"] and run["frozen_objects_at_exit"] == 0,
            f"{name} left Python GC in a different state")
    if name != "freeze":
        before, boundary, after = (run["stock_boundaries"][key] for key in
                                   ("after_warmup", "before_measured", "after_measured"))
        require(run["gc"] is None and not run["trim_events"] and all(
            state["enabled"] and state["freeze_count"] == 0 for state in (before, boundary, after)
        ), f"{name} unexpectedly used trim or GC freeze")
        return

    gc = run["gc"]
    normal = gc["normalization"]
    freeze, unfreeze = gc["freeze"], gc["unfreeze"]
    before, start, end, cleanup = (
        gc[key] for key in ("before_collect", "before_measured", "after_measured", "after_cleanup")
    )
    require(gc["mode"] == "freeze" and gc["run_succeeded"], "The actual GC adapter did not finish")
    for window in (warmup, measured):
        saved = gc[window["epoch"]]
        require(all(window[key] == saved[key] for key in ("start_ns", "drained_ns", "clock_closed_ns", "completed")),
                f"GC boundary drifted from {window['epoch']} evidence")
    require(warmup["drained_ns"] <= gc["warmup"]["closed_ns"] <= before["at_ns"] <= normal["start_ns"]
            < normal["stop_ns"] <= freeze["start_ns"] < freeze["stop_ns"] <= start["at_ns"]
            <= gc["attached_ns"] <= measured["start_ns"] <= run["frame"][WARMUP]["claim_ns"]
            < measured["drained_ns"] <= gc["measured"]["closed_ns"] <= gc["detached_ns"] <= end["at_ns"]
            <= unfreeze["start_ns"] < unfreeze["stop_ns"] <= cleanup["at_ns"],
            "Warmup, collection, freeze, measured drain and cleanup are out of order")
    require(all(state["enabled"] and state["threshold"] == before["threshold"]
                for state in (before, start, end, cleanup)), "Automatic GC changed")
    require(before["freeze_count"] == cleanup["freeze_count"] == 0
            and 0 < end["freeze_count"] <= start["freeze_count"], "Frozen objects did not persist through measurement")
    first, last = before["stats"][2], start["stats"][2]
    require(last["collections"] - first["collections"] == 1
            and normal["collected"] == last["collected"] - first["collected"]
            + last["uncollectable"] - first["uncollectable"], "One full CPython collection was not proved")

    event, = run["trim_events"]
    release = run["completed"][WARMUP + TRIM - 1]
    require(measured["allocator_trim"]["interval_completed_pairs"] == TRIM
            and measured["allocator_trim"]["calls"] == 1
            and event["completed_pairs"] == TRIM and event["capture_id"] == release["capture_id"]
            and event["frame"] == release["frame"] and event["epoch"] == "measured"
            and release["at_ns"] <= event["policy_start_ns"] <= event["trim_begin_ns"] < event["trim_end_ns"]
            <= event["policy_end_ns"] == event["at_ns"] <= run["frame"][WARMUP + TRIM]["claim_ns"]
            and event["result"] in (0, 1), "Native malloc_trim did not run between measured pairs 64 and 65")


def verify(evidence):
    preservation = evidence["preservation"]
    require(preservation["before_sha256"] == preservation["after_sha256"]
            and preservation["exit_codes"] == dict.fromkeys(CASES, 0),
            "Protected inputs changed or a replay process did not exit successfully")
    runs = evidence["runs"]
    require(set(runs) == set(CASES), "Missing replay arm")
    count = WARMUP + MEASURED
    reference = runs["original"]
    require(reference["runner_sha256"] == RECORDED_RUNNER, "Recorded runner differs from audited source")
    common_modes = (
        "architecture", "nice", "torch_version", "numpy_version", "numba_threads",
        "numba_threading_layer", "torch_threads", "torch_interop_threads", "cpu_affinity",
        "archive_manifest_sha256", "archive_bytes_per_pair", "samples_per_channel", "pf",
    )
    for name in CASES:
        run = runs[name]
        mode = run["modes"]
        warmup, measured = run["windows"]
        require(run["host"].split(".")[0] == "pispf01" and run["python"] == reference["python"]
                and mode["architecture"] == "aarch64" and mode["nice"] == 19
                and run["runner_sha256"] == reference["runner_sha256"],
                f"{name} ran on a different host or with a different harness")
        require(all(mode[key] == reference["modes"][key] for key in common_modes),
                f"{name} changed a shared inference setting")
        require(mode["archive_manifest_sha256"] == ARCHIVE and mode["samples_per_channel"] == 524_288
                and mode["archive_bytes_per_pair"] == 16 * 1024**2 and mode["archive_fixture_pairs_preloaded"] == count
                and not mode["record"] and mode["radio_contexts_opened"] == mode["estimated_transport_iq_bytes"] == 0,
                f"{name} changed fixture geometry or performed hardware I/O")
        require(mode["pf"]["particles"] == 32768 and mode["pf"]["seed"] == 0
                and mode["pf"]["dt_per_accepted_observation"] == 1.0 and mode["pf"]["trajectory_steps"] == count,
                f"{name} changed the causal particle filter")
        require(all(mode["source_sha256"].get(key) == value for key, value in INPUT_IDENTITIES.items()),
                f"{name} changed a pinned dependency")
        require(mode["target_hz"] == (2 if name == "original" else 4)
                and mode["snapshot_stage"] == ("ready" if name == "original" else "inference")
                and mode["counts"] == dict(warmup=WARMUP, completed=MEASURED, error=0)
                and warmup["completed"] == WARMUP and measured["completed"] == measured["admitted"] == MEASURED
                and measured["opportunity_count"] == MEASURED
                and measured["busy"] == measured["expired"] == measured["expired_ready"] == 0
                and not measured["error"] and mode["forwards"] == len(run["frame"]) == count
                and len(run["completed"]) == count, f"{name} did not process exactly 8 warmup and 72 measured pairs")
        require(run["input_schema"] == reference["input_schema"], f"{name} changed archived metadata fields")
        for ridx in range(2):
            radios = [row["radio"][ridx] for row in run["frame"]]
            for key in ("source_index", "iq_sha256", "source_timestamp_s"):
                require(len({radio[key] for radio in radios}) == count, f"{name} repeated receiver {ridx} {key}")
            require(set(("heading", "gps_lat", "gps_long", "rx_theta_in_pis", "rssis", "gains",
                         "system_timestamp", "rx_spacing", "rx_bandwidth", "rx_lo"))
                    <= set(run["input_schema"][ridx]["archive"]), f"{name} dropped pose or RF metadata")
        verify_gc(name, run)

    stock_sources = runs["stock"]["modes"]["source_sha256"]
    original_sources = reference["modes"]["source_sha256"]
    common = stock_sources.keys() & original_sources.keys()
    original_delta = {"segmentation.py", "windowed_preprocessing.py"}
    require(stock_sources.keys() - original_sources.keys() == {"candidate_snapshot.py"}
            and original_sources.keys() <= stock_sources.keys()
            and {key for key in common if stock_sources[key] != original_sources[key]} == original_delta
            and stock_sources == runs["freeze"]["modes"]["source_sha256"],
            "The original and promoted DSP overlays were not the only source differences")

    exact = ("radio", "metadata", "inputs", "heads", "north", "output", "pf")
    for name, run in runs.items():
        previous_warmup_tick = -1
        for index, (old, row, completion) in enumerate(zip(
            reference["frame"], run["frame"], run["completed"], strict=True,
        )):
            epoch, tick = row["capture_id"].split(":")
            if index < WARMUP:
                require(epoch == "warmup" and int(tick) > previous_warmup_tick,
                        f"{name} misordered warmup tick at frame {index}")
                previous_warmup_tick = int(tick)
            else:
                require(row["capture_id"] == f"measured:{index - WARMUP}", f"{name} misordered measured tick")
            require(row["frame"] == completion["frame"] == index and row["archive_frame"] == [index] * 2
                    and row["capture_id"] == completion["capture_id"]
                    and row["warmup"] is (index < WARMUP) and row["status"] == "ok" and row["airborne_bytes"] == 0
                    and row["radio"][0]["iq_sha256"] != row["radio"][1]["iq_sha256"]
                    and row["claim_ns"] <= row["finish_ns"] <= completion["at_ns"],
                    f"{name} changed sequence or receiver identity at frame {index}")
            require(row["renderer_source_indices"] == [radio["source_index"] for radio in row["radio"]]
                    and row["array_aliases"] == [name == "freeze"] * 2,
                    f"{name} used the wrong IQ copy path at frame {index}")
            for field in exact:
                require(row[field] == old[field], f"{name} differs from original frame {index} in {field}")
            for got, expected_features in zip(row["features"], old["features"], strict=True):
                require(got["fields"] == expected_features["fields"]
                        and got["regular"] == expected_features["regular"], f"{name} changed rendered frame {index}")
                require(set(got["omitted"]) == OMISSIONS and all(
                    (value == ["NoneType"]) is (name != "original") for value in got["omitted"].values()
                ), f"{name} changed the archive-only statistic policy at frame {index}")
            require(set(row["pf"]) == set(PF), f"{name} lost particle filter evidence at frame {index}")
    event = runs["freeze"]["trim_events"][0]
    past_trim = [row for row in runs["freeze"]["frame"] if row["claim_ns"] > event["trim_end_ns"]]
    require(len(past_trim) == MEASURED - TRIM, "Wrong number of compared frames after native trim")
    ancestry = sum(row["pf"]["ancestors"] is not None for row in reference["frame"])
    require(ancestry > 0, "This replay never exercised particle resampling")

    historical = evidence.get("historical")
    if historical is not None:
        require(len(historical) == 72 and all(
            row == {key: current[key] for key in ("frame", "warmup", "radio", "output")}
            for row, current in zip(historical, reference["frame"][:72], strict=True)
        ), "Fresh original does not match saved pre-promotion stock replay outputs")
    gc = runs["freeze"]["gc"]
    return dict(
        passed=True, original_rendered_features_and_model_pf_pairs=count, warmup_pairs=WARMUP,
        measured_pairs=MEASURED, post_trim_exact_pairs=len(past_trim), exact_resampling_steps=ancestry,
        exact_compared_fields=[*exact, "features excluding two archive-only statistics"],
        inference_only_omitted=sorted(OMISSIONS), historical_stock_pairs=len(historical) if historical else 0,
        historical_stock_sha256=OLD_FRAMES if historical else None,
        recorded_runner_sha256=RECORDED_RUNNER,
        archive_manifest_sha256=ARCHIVE, checkpoint_and_config_sha256={
            key: reference["modes"]["source_sha256"][key]
            for key in ("model/config.yml", "model/checkpoint_e1_s100000.pth")
        },
        generation2_collections_after_warmup=1, frozen_objects_before_pairs=gc["before_measured"]["freeze_count"],
        frozen_objects_after_drain=gc["after_measured"]["freeze_count"],
        frozen_objects_after_cleanup=gc["after_cleanup"]["freeze_count"],
        trim_event=event, hardware_radio_contexts=0,
        preservation=preservation,
        runs={name: dict(arm=run["modes"]["snapshot_stage"], hz=run["modes"]["target_hz"],
                         model_and_source_sha256=run["modes"]["source_sha256"])
              for name, run in runs.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--runs", type=Path)
    inputs.add_argument("--evidence", type=Path)
    parser.add_argument("--historical-stock", type=Path)
    parser.add_argument("--save-evidence", type=Path)
    args = parser.parse_args()
    if args.runs:
        evidence = dict(
            runs={name: collect_case(args.runs / name) for name in CASES},
            preservation=dict(
                before_sha256=file_hash(args.runs / "protected_before.txt"),
                after_sha256=file_hash(args.runs / "protected_after.txt"),
                exit_codes={name: int((args.runs / f"{name}.status").read_text()) for name in CASES},
            ),
        )
    else:
        with gzip.open(args.evidence, "rt") as stream:
            evidence = json.load(stream)
    if args.historical_stock:
        require(file_hash(args.historical_stock) == OLD_FRAMES, "Historical stock evidence hash changed")
        evidence["historical"] = [primary(row) for row in rows(args.historical_stock)]
    verified = verify(evidence)
    if args.save_evidence:
        with args.save_evidence.open("xb") as destination:
            record = json.dumps(evidence, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            destination.write(gzip.compress(record, mtime=0))
    print(json.dumps(verified, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
