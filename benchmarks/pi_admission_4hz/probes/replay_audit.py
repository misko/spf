"""Run the previous unmodified replay on a manifest of the new live audit archive."""

from functools import partial
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np


JOB = Path(__file__).resolve().parents[1]
FROZEN = JOB.parent / "2026_11_28_fp32_paired_100k"
PROMOTION = JOB.parent / "2026_11_29_dsp_promotion"
REPLAY = JOB / "replay_input"
LIVE_AUDIT = JOB / "results/byte_audit_on"
PREVIOUS_RUNNER = JOB.parent / "2026_11_29_no_record/runner"


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_frames(run):
    return [json.loads(line) for line in (run / "frames.jsonl").read_text().splitlines()]


def prepare():
    summary = json.loads((LIVE_AUDIT / "summary.json").read_text())
    rows = read_frames(LIVE_AUDIT)
    warmup = summary["counts"]["warmup"]
    scored = summary["counts"]["completed"]
    if (not summary["audit_features"] or summary["verified_recorded_iq_arrays"] != 2 * len(rows)
            or len(rows) != warmup + scored or scored < 2
            or summary["archive"]["written_frames"] != [row["frame"] for row in rows]
            or [row["warmup"] for row in rows] != [True] * warmup + [False] * scored):
        raise RuntimeError("Live audit archive is incomplete")
    capture = LIVE_AUDIT / "live_capture.yaml"
    manifest = json.loads((FROZEN / "reference/native.json").read_text())
    inputs = {
        "source_yaml_sha256": sha(capture),
        "config": manifest["config"],
        "checkpoint": manifest["checkpoint"],
        "source_archive": str(LIVE_AUDIT / "iq.zarr"),
        "source_frame_count": len(rows),
        "warmup_frame_count": warmup,
        "scored_frame_count": scored,
    }
    (REPLAY / "input").mkdir(parents=True)
    (REPLAY / "reference").mkdir()
    (REPLAY / "input/capture.yaml").symlink_to(capture)
    (REPLAY / "input/capture.zarr").symlink_to(LIVE_AUDIT / "iq.zarr")
    (REPLAY / "model").symlink_to(FROZEN / "model")
    (REPLAY / "reference/native.json").write_text(json.dumps(inputs, indent=2) + "\n")
    indices = np.arange(len(rows))
    np.savez(REPLAY / "reference/native.npz", frame_indices=indices,
             source_indices=np.repeat(indices[:, None], 2, axis=1),
             source_timestamps=[[radio["capture_unix_s"] for radio in row["radios"]] for row in rows],
             iq_sha256=[[radio["iq_sha256"] for radio in row["radios"]] for row in rows])


def replay_arm(arm):
    sys.path.insert(0, str(PREVIOUS_RUNNER))
    import io_overlap_run_live
    from queue_adapter import open_dataset
    import replay
    import torch

    source = PROMOTION / arm
    out = JOB / "results" / f"archived_live_{arm}"
    baseline = {
        "segmentation.py": "39fb42a1aac083546cbc185ebe308f59c251659efdd125b41ac10f3d690826a5",
        "windowed_preprocessing.py": "ef6ee060712a95c8467cd8055f9df6d540950f34ea2aba4ece009cc366172a43",
    }
    promoted = {
        "segmentation.py": "516f0ad604ccc8d4091fe0a122aeb8d2dfc60e97d54f93af19c74e1fc7b74117",
        "windowed_preprocessing.py": "72631e543b295830c61602ad38fccca6b58f6cfda011e05eff843be87cb3affe",
    }
    expected = baseline if arm == "baseline" else promoted
    if any(sha(source / "spf/dataset" / name) != digest for name, digest in expected.items()):
        raise RuntimeError(f"Unexpected {arm} source identity")
    if Path(replay.__file__).resolve() != PREVIOUS_RUNNER / "replay.py":
        raise RuntimeError("Unexpected replay implementation")
    torch.set_num_threads(4)
    benchmark = io_overlap_run_live.benchmark
    digest = io_overlap_run_live.digest

    def use_archive_overlap(args, *items, **kwargs):
        args.overlap_archive = True
        return benchmark(args, *items, **kwargs)

    def digest_with_empty_arrays(value):
        if np.asarray(value).size == 0:
            return sha256(b"").hexdigest()
        return digest(value)

    reference = json.loads((REPLAY / "reference/native.json").read_text())
    argv = [sys.argv[0], "--bundle", str(REPLAY), "--source", str(source), "--out", str(out),
            "--pairs", str(reference["scored_frame_count"]), "--warmup", str(reference["warmup_frame_count"]),
            "--hz", "2", "--prefetch", "--audit-features"]
    with (patch.object(sys, "argv", argv),
          patch.object(io_overlap_run_live, "benchmark", use_archive_overlap),
          patch.object(io_overlap_run_live, "digest", digest_with_empty_arrays)):
        nonempty = np.arange(6, dtype=np.uint64).reshape(3, 2)
        empty = np.empty((0, 2), dtype=np.uint64)
        empty_metadata = replay.field_digest(empty)
        if (digest_with_empty_arrays(nonempty) != digest(nonempty)
                or empty_metadata != ["numpy.ndarray", "uint64", [0, 2], sha256(b"").hexdigest()]):
            raise RuntimeError("Audit digest changed nonempty bytes or lost the empty array representation")
        replay.main(dataset_factory=partial(open_dataset, "thread"))
    (out / "legacy_digest_adapter.json").write_text(json.dumps(dict(
        verified_nonempty_digest_matches_original=True, empty_metadata_shape_dtype_and_sha256=empty_metadata,
    ), indent=2) + "\n")


def compare():
    sys.path.insert(0, str(PREVIOUS_RUNNER))
    from check_parity import compare as check_parity

    baseline = JOB / "results/archived_live_baseline"
    promoted = JOB / "results/archived_live_promoted"
    reference = json.loads((REPLAY / "reference/native.json").read_text())
    # The previous CLI's audit flag is tied to a 72-frame reference.
    proof = check_parity(baseline, promoted, require_audit=False)
    proof["exact"]["audit_artifacts"] = all(name in proof["exact"] for name in (
        "rendered_fields", "craft_single", "craft_paired", "model_input_sha256", "model_output_sha256",
    ))
    proof["exact"]["source_metadata_sha256"] = all(
        left["source_metadata_sha256"] and left["source_metadata_sha256"] == right["source_metadata_sha256"]
        for first, second in zip(read_frames(baseline), read_frames(promoted), strict=True)
        for left, right in zip(first["radios"], second["radios"], strict=True)
    )
    proof.update(warmup_pairs=reference["warmup_frame_count"], scored_pairs=reference["scored_frame_count"],
                 audit_required=True)
    keys = ("model_input_sha256", "model_output_sha256", "north_likelihood_sha256",
            "single_likelihoods", "paired_likelihoods", "mean", "variance")
    proof["capture_to_promoted_replay"] = {
        key: all(first[key] == second[key] for first, second in zip(
            read_frames(LIVE_AUDIT), read_frames(promoted), strict=True)) for key in keys
    }
    proof["passed"] = (proof["pairs"] == reference["source_frame_count"] and all(proof["exact"].values())
                       and all(proof["capture_to_promoted_replay"].values()))
    proof["replay_logic_sha256"] = sha(PREVIOUS_RUNNER / "replay.py")
    proof["headline_timing"] = False
    path = JOB / "results/archived_live_parity.json"
    path.write_text(json.dumps(proof, indent=2) + "\n")
    if not proof["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "prepare":
        prepare()
    elif mode == "compare":
        compare()
    elif mode in ("baseline", "promoted"):
        replay_arm(mode)
    else:
        raise SystemExit(f"Unknown replay audit mode {mode}")
