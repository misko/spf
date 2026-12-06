"""Compare the archived RO3 tracks and the new complete x86 replay traces."""

import argparse
import gzip
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path

import numpy as np


RECORDING = "rover_20260807_012743_c94d6e7c"
PAIRS = 684
FILES = {
    "batch": f"pf/{RECORDING}.reference.npz",
    "capture_track": f"pf/capture_native_full_hard/{RECORDING}.comparison.npz",
    "capture_outputs": f"capture_native/full/{RECORDING}.npz",
    "merged_live_outputs": f"replay/full_hard/{RECORDING}.npz",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def describe(array):
    return [array.dtype.str, list(array.shape), sha256(array.tobytes()).hexdigest()]


def digest_heads(single, paired):
    payload = {"single": describe(single), "paired": describe(paired)}
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def scores(track, truth):
    error = (track.astype("float64") - truth.astype("float64") + np.pi) % (2 * np.pi) - np.pi
    require(error.shape == (PAIRS,) and np.isfinite(error).all(), "Invalid track errors")
    median, p90 = np.percentile(np.abs(error), [50, 90], method="linear")
    names = ("rmse_deg", "median_absolute_error_deg", "p90_absolute_error_deg")
    return dict(zip(names, np.degrees([np.sqrt(np.mean(error ** 2)), median, p90]).tolist(), strict=True))


def compare_trace(directory, arm, identities, expected):
    run = json.loads((directory / f"{arm}.json").read_text())
    path = directory / f"{arm}.jsonl.gz"
    trace_hash = file_sha256(path)
    require(trace_hash == run["output_trace_sha256"], f"{arm} trace hash mismatch")
    require(run["arm"] == arm and run["pairs"] == PAIRS and run["seed"] == 0
            and run["nice"] == 19 and run["architecture"] == "x86_64"
            and run["particle_count"] == 32768, f"{arm} run identity changed")
    run["steering_sha256"] = [array[2] for array in run["steering"]]
    require(all(run[key] == value for key, value in identities.items()), f"{arm} fixture identity changed")

    groups = (
        "source_indices", "source_iq", "paired_craft_head", "unrotated_single_head_control",
        "north_outputs", "pf_mean", "pf_variance",
    )
    matches = dict.fromkeys(groups, 0)
    first = {}
    checked = 0
    with gzip.open(path, "rt") as stream:
        for frame, line in enumerate(stream):
            row = json.loads(line)
            require(frame < PAIRS and row["frame"] == frame, f"{arm} frames out of order")
            actual = (
                [radio["index"] for radio in row["source"]],
                [radio["sha256"] for radio in row["source"]],
                row["heads"]["paired"], row["heads"]["single"], row["north_likelihoods"],
                *row["estimate"],
            )
            for key, found, saved in zip(groups, actual, expected[frame], strict=True):
                if found == saved:
                    matches[key] += 1
                elif key not in first:
                    first[key] = {"frame": frame, "expected": saved, "actual": found}
            checked += 1
    require(checked == PAIRS, f"{arm} trace ended after {checked} frames")
    first_group = next(iter(first), None)
    return {
        "trace": path.name,
        "trace_sha256": trace_hash,
        "runtime": {key: run[key] for key in ("architecture", "python", "numpy", "numba", "torch", "nice")},
        "matching_frames": matches,
        "first_difference_by_group": first,
        "first_difference": {"frame": first[first_group]["frame"], "group": first_group} if first_group else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history_root", type=Path, help="Raw live FP32 archival results directory")
    parser.add_argument("replay_directory", type=Path, help="Directory with arm metadata and compressed traces")
    parser.add_argument("--arms", choices=("stock", "optimized"), nargs="+", default=("stock", "optimized"))
    args = parser.parse_args()
    require(os.nice(0) == 19, "Run at nice +19")
    paths = {name: args.history_root / relative for name, relative in FILES.items()}
    evidence = {name: {"file": FILES[name], "sha256": file_sha256(path)} for name, path in paths.items()}
    prior = json.loads(paths["capture_track"].with_suffix(".json").read_text())
    native_metadata = json.loads(paths["capture_outputs"].with_suffix(".json").read_text())
    merged_metadata = json.loads(paths["merged_live_outputs"].with_suffix(".json").read_text())
    batch_mount = [receiver["theta-in-pis"] for receiver in merged_metadata["capture_calibration"]["receivers"]]
    capture_mount = native_metadata["capture_theta_in_pis"]
    require(prior["reference_path_sha256"] == evidence["batch"]["sha256"]
            and prior["live_path_sha256"] == evidence["capture_outputs"]["sha256"],
            "Archived comparison referents changed")
    with (
        np.load(paths["batch"], allow_pickle=False) as batch,
        np.load(paths["capture_track"], allow_pickle=False) as capture,
        np.load(paths["capture_outputs"], allow_pickle=False) as outputs,
        np.load(paths["merged_live_outputs"], allow_pickle=False) as merged,
    ):
        frames = np.arange(PAIRS)
        for array in (capture["frames"], outputs["frame_indices"], merged["frame_indices"]):
            np.testing.assert_array_equal(array, frames)
        np.testing.assert_array_equal(outputs["source_indices"], np.broadcast_to(frames[:, None], (PAIRS, 2)))
        np.testing.assert_array_equal(batch["seeds"], [0, 1, 2])
        require(describe(batch["seeds"]) == describe(capture["seeds"]), "Seed lists differ")
        for dataset in (capture, merged):
            for key in ("truth", "timestamps"):
                require(describe(batch[key]) == describe(dataset[key]), f"Shared {key} differed")
        require(describe(batch["timestamps"]) == describe(outputs["source_timestamps"][:, 0]),
                "Receiver 0 timestamps differ from the scoring clock")
        for key in ("mean", "variance"):
            require(describe(batch[key]) == describe(capture[f"reference_{key}"]),
                    f"Historical batch {key} differed from the archived comparison")
        truth = batch["truth"]
        batch_track = batch["mean"][0]
        capture_track, capture_variance = capture["live_mean"][0], capture["live_variance"][0]
        # The live north transform leaves the single head unrotated. The trace's separate
        # single-head digest checks these matched-IQ bytes before using the combined digest.
        singles = merged["single_local"][:, :, None, :]
        craft = outputs["craft_both"][:, :, None, :]
        north = outputs["north_both"][:, :, None, :]
        require(describe(north[:, 0, 0])[2] == prior["live_likelihood_sha256"],
                "Saved receiver 0 posterior differs from the one used by the archived filter")
        expected = [
            (indices.tolist(), iq.tolist(), describe(paired), describe(single),
             [digest_heads(s, n) for s, n in zip(single, paired_north, strict=True)],
             describe(mean), describe(variance))
            for indices, iq, paired, single, paired_north, mean, variance in
            zip(outputs["source_indices"], outputs["iq_sha256"], craft, singles, north,
                capture_track, capture_variance, strict=True)
        ]
        historic = {
            "truth_array_sha256": describe(truth)[2],
            "scoring_clock_array_sha256": describe(batch["timestamps"])[2],
            "batch": {"theta_in_pis": batch_mount, "scores": scores(batch_track[:, 0], truth)},
            "capture_native": {"theta_in_pis": capture_mount, "scores": scores(capture_track[:, 0], truth)},
        }
    seed_zero = prior["trials"][0]
    require(seed_zero["seed"] == 0, "Archived scores are for a different seed")
    for arm, prior_key in (("batch", "reference_prefix_metrics"), ("capture_native", "live_prefix_metrics")):
        require(list(historic[arm]["scores"].values()) ==
                [seed_zero[prior_key][key] for key in ("rmse_deg", "median_deg", "p90_deg")],
                f"Recomputed {arm} scores differ from the archived scores")
    identities = {
        "manifest_sha256": evidence["capture_outputs"]["sha256"],
        "capture_yaml_sha256": native_metadata["source_yaml_sha256"],
        "checkpoint": {"config.yml": native_metadata["config"]["sha256"],
                       "checkpoint_e1_s100000.pth": native_metadata["checkpoint"]["sha256"]},
        "capture_theta_in_pis": capture_mount,
        "steering_sha256": native_metadata["steering_sha256"],
    }
    compared = {arm: compare_trace(args.replay_directory, arm, identities, expected) for arm in args.arms}
    print(json.dumps({"recording": RECORDING, "frames": PAIRS, "seed": 0, "historical_inputs": evidence,
                      "historical_gps_scores": historic, "fresh_vs_saved_capture_native": compared},
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
