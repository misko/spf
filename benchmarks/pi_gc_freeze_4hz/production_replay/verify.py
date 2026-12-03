"""Compare a production replay with the original recorded-data references."""

import argparse
from collections import Counter
from hashlib import file_digest, sha256
import gzip
from itertools import zip_longest
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SESSIONS = {
    "ro3": ("rover_20260807_012743_c94d6e7c", 684, "full/", "full_hard/", "_full_hard"),
    "ro1": ("rover_20260807_011515_34affb13", 128, "", "", ""),
}
GEOMETRY = {
    "rx_theta_in_pis": "theta-in-pis",
    "rx_spacing": "antenna-spacing-m",
    "rx_lo": "f-carrier",
    "rx_bandwidth": "bandwidth",
}
SAVED_GROUPS = (
    "source_indices", "source_iq", "source_timestamps", "capture_headings_in_pis", "capture_geometry",
    "single_head", "paired_head", "north_likelihoods", "pf_mean", "pf_variance",
)
STOCK_GROUPS = ("source_metadata", "rendered_features", "model_inputs", "particles_and_weights")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stable_json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def fingerprint(value):
    return sha256(stable_json(value).encode()).hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def array_digest(array):
    return [array.dtype.str, list(array.shape), sha256(array.tobytes()).hexdigest()]


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def saved_rows(paths, geometry, count):
    import numpy as np

    with (
        np.load(paths["capture_outputs"], allow_pickle=False) as native,
        np.load(paths["merged_outputs"], allow_pickle=False) as merged,
        np.load(paths["capture_pf"], allow_pickle=False) as pf,
    ):
        for actual in (native["frame_indices"], merged["frame_indices"], pf["frames"]):
            np.testing.assert_array_equal(actual, np.arange(count))
        np.testing.assert_array_equal(native["source_indices"], np.repeat(np.arange(count)[:, None], 2, axis=1))
        np.testing.assert_array_equal(pf["timestamps"], native["source_timestamps"][:, 0])
        np.testing.assert_array_equal(merged["timestamps"], pf["timestamps"])
        seed_index = pf["seeds"].tolist().index(0)
        single = merged["single_local"][:, :, None, :]
        paired = native["craft_both"][:, :, None, :]
        north = native["north_both"][:, :, None, :]
        np.testing.assert_array_equal(north[:, 0, 0], native["north_r0"])
        native_indices, native_iq, native_timestamps, native_headings = (
            native[key] for key in ("source_indices", "iq_sha256", "source_timestamps", "headings_pis")
        )
        means, variances, batch_means, batch_variances = (
            pf[key][seed_index] for key in ("live_mean", "live_variance", "reference_mean", "reference_variance")
        )
        for frame in range(count):
            yield {
                "source_indices": native_indices[frame].tolist(),
                "source_iq": native_iq[frame].tolist(),
                "source_timestamps": native_timestamps[frame].tolist(),
                "capture_headings_in_pis": array_digest(native_headings[frame]),
                "capture_geometry": geometry,
                "single_head": array_digest(single[frame]),
                "paired_head": array_digest(paired[frame]),
                "north_likelihoods": [
                    fingerprint({"single": array_digest(local), "paired": array_digest(rotated)})
                    for local, rotated in zip(single[frame], north[frame], strict=True)
                ],
                "pf_mean": array_digest(means[frame]),
                "pf_variance": array_digest(variances[frame]),
            }, {
                "pf_mean": array_digest(batch_means[frame]),
                "pf_variance": array_digest(batch_variances[frame]),
            }


def production_fields(row):
    import numpy as np

    radios = row["source"]
    require(len(radios) == 2 and row["heading_source"] == "archive", f"Missing archived radio pose at {row['frame']}")
    emitted_estimates = [array_digest(np.asarray(row[key], dtype="<f8")) for key in ("mean", "variance")]
    require(emitted_estimates == row["estimate"], f"Emitted estimates differ from audit at {row['frame']}")
    return {
        "source_indices": [radio["index"] for radio in radios],
        "source_iq": [radio["sha256"] for radio in radios],
        "source_timestamps": [radio["system_timestamp"] for radio in radios],
        "capture_headings_in_pis": array_digest(np.array([r["heading_in_pis"] for r in radios], dtype="<f4")),
        "capture_geometry": [{key: float(radio[key]) for key in GEOMETRY} for radio in radios],
        "single_head": row["heads"]["single"],
        "paired_head": row["heads"]["paired"],
        "north_likelihoods": row["north_likelihoods"],
        "pf_mean": row["estimate"][0],
        "pf_variance": row["estimate"][1],
        **stock_fields(row),
    }


def stock_fields(row):
    return {
        "source_metadata": [radio["metadata"] for radio in row["source"]],
        "rendered_features": row["rendered_features"],
        "model_inputs": row["model_inputs"],
        "particles_and_weights": row["particles_and_weights"],
    }


def comparison_rows(production, saved, stock):
    for frame, (actual, reference, original) in enumerate(zip_longest(production, saved, stock)):
        require(all(row is not None for row in (actual, reference, original)), f"Missing output row at frame {frame}")
        require(actual["frame"] == actual["pair_index"] == original["frame"] == frame,
                f"Replay frame sequence differs at frame {frame}")
        require(actual["warmup"] is (frame < 8), f"Replay warmup boundary differs at frame {frame}")
        archived, negative = reference
        expected = {**archived, **stock_fields(original)}
        yield {
            "frame": frame,
            "expected": {key: fingerprint(value) for key, value in expected.items()},
            "production": {key: fingerprint(value) for key, value in production_fields(actual).items()},
            "historical_batch_pf": {key: fingerprint(value) for key, value in negative.items()},
            "rendered_record": {"stock": original["rendered"], "production": actual["rendered_record"]},
        }


def summarize(rows, expected_count):
    groups = SAVED_GROUPS + STOCK_GROUPS
    negative_groups = ("pf_mean", "pf_variance")
    matches = Counter(dict.fromkeys(groups, 0))
    negatives = Counter(dict.fromkeys(negative_groups, 0))
    first = {}
    first_negative = {}
    first_rendered_record_difference = None
    rendered_record_differences = 0
    checked = 0
    for frame, row in enumerate(rows):
        require(row["frame"] == frame and frame < expected_count, f"Projection out of sequence at frame {frame}")
        expected, actual, negative = (row[name] for name in ("expected", "production", "historical_batch_pf"))
        require(set(expected) == set(actual) == set(groups), f"Missing parity fields at frame {frame}")
        require(set(negative) == set(negative_groups), f"Missing historical batch PF at frame {frame}")
        for key in groups:
            if actual[key] == expected[key]:
                matches[key] += 1
            else:
                first.setdefault(key, {"frame": frame, "field": key, "expected": expected[key], "actual": actual[key]})
        for key in negative_groups:
            if negative[key] != expected[key]:
                negatives[key] += 1
                first_negative.setdefault(key, frame)
        records = row["rendered_record"]
        if records["stock"] != records["production"]:
            rendered_record_differences += 1
            if first_rendered_record_difference is None:
                first_rendered_record_difference = frame
        checked += 1
    require(checked == expected_count, f"Expected {expected_count} frames, checked {checked}")
    require(set(first_negative) == set(negative_groups), "Historical batch negative control matched the capture PF")
    return {
        "passed": not first,
        "matching_frames": dict(matches),
        "first_mismatch": next(iter(first.values()), None),
        "first_mismatch_by_field": first,
        "historical_batch_pf_control": {
            "differing_frames": dict(negatives),
            "first_mismatch_by_field": first_negative,
        },
        "full_rendered_record": {"differing_frames": rendered_record_differences,
                                 "first_mismatch": first_rendered_record_difference},
    }


def verify_published(directory):
    for recording, (_, count, *_paths) in SESSIONS.items():
        result = json.loads((directory / f"{recording}.json").read_text())
        projection = directory / f"{recording}.jsonl.gz"
        require(hash_file(projection) == result["projection_sha256"], f"Changed {recording} projection")
        require(summarize(read_rows(projection), count) == result["comparison"], f"Changed {recording} comparison")
        require(result["comparison"]["passed"], f"{recording} parity failed")
        require(result["altered_mount_control"]["rejected"], f"{recording} geometry control failed")
        print(f"{recording.upper()} verified on {count} pairs")


def reject_altered_mount(command, config, directory, environment):
    import yaml

    receiver = config["receivers"][0]
    native_mount = receiver["theta-in-pis"]
    receiver["theta-in-pis"] = native_mount + 1
    with TemporaryDirectory(dir=directory) as scratch:
        capture = Path(scratch) / "altered_mount.yaml"
        capture.write_text(yaml.safe_dump(config))
        output = Path(scratch) / "production.jsonl"
        run = subprocess.run([*command, "--capture-config", str(capture), "--frames", "1", "--output", str(output)],
                             cwd=ROOT, env=environment, capture_output=True, text=True)
        error = "archived rx_theta_in_pis disagrees with capture geometry"
        require(run.returncode != 0 and error in run.stderr and (not output.exists() or output.stat().st_size == 0),
                f"Production did not reject the altered receiver mount before emitting an estimate: {run.stderr}")
        return {"rejected": True, "frame": 0, "receiver": 0, "reference_theta_in_pis": native_mount,
                "altered_theta_in_pis": receiver["theta-in-pis"], "altered_capture_sha256": hash_file(capture),
                "message": error}


def compare(args):
    import numpy as np
    import numba
    import torch
    import yaml

    session, count, native_prefix, merged_prefix, pf_suffix = SESSIONS[args.recording]
    relative = {
        "capture_outputs": f"capture_native/{native_prefix}{session}.npz",
        "merged_outputs": f"replay/{merged_prefix}{session}.npz",
        "capture_pf": f"pf/capture_native{pf_suffix}/{session}.comparison.npz",
    }
    paths = {key: args.history / name for key, name in relative.items()}
    identities = {key: {"file": relative[key], "sha256": hash_file(path)} for key, path in paths.items()}
    manifest = json.loads(paths["capture_outputs"].with_suffix(".json").read_text())
    capture_pf = json.loads(paths["capture_pf"].with_suffix(".json").read_text())
    require(capture_pf["live_path_sha256"] == identities["capture_outputs"]["sha256"],
            "Historical PF references different capture-native outputs")
    source = args.archive / "data.mdb"
    capture_hash = hash_file(args.capture_config)
    model_config = args.model / "config.yml"
    checkpoint = args.model / "checkpoint_e1_s100000.pth"
    require(args.archive.name == Path(manifest["source"]).name, "Archive differs from the historical capture")
    require(capture_hash == manifest["source_yaml_sha256"], "Capture YAML differs from the historical capture")
    for key, path in (("config", model_config), ("checkpoint", checkpoint)):
        require(hash_file(path) == manifest[key]["sha256"], f"Frozen model {key} differs from the historical model")
    config = yaml.safe_load(args.capture_config.read_text())
    geometry = [{key: float(rx[yaml_key]) for key, yaml_key in GEOMETRY.items()} for rx in config["receivers"]]
    require([rx["rx_theta_in_pis"] for rx in geometry] == manifest["capture_theta_in_pis"],
            "Capture YAML receiver mounts differ from the historical capture")
    stock_info = json.loads(args.stock.with_name("stock.json").read_text())
    stock_hash = hash_file(args.stock)
    require(stock_info["output_trace_sha256"] == stock_hash
            and stock_info["pairs"] == count and stock_info["arm"] == "stock"
            and stock_info["archive"] == args.archive.name and stock_info["seed"] == 0
            and stock_info["particle_count"] == 32768
            and stock_info["manifest_sha256"] == identities["capture_outputs"]["sha256"]
            and stock_info["capture_yaml_sha256"] == capture_hash
            and stock_info["checkpoint"] == {model_config.name: manifest["config"]["sha256"],
                                             checkpoint.name: manifest["checkpoint"]["sha256"]}
            and [item[2] for item in stock_info["steering"]] == manifest["steering_sha256"],
            "Stock trace differs from the original replay")
    versions = {"host": platform.node(), "architecture": platform.machine(), "python": platform.python_version(),
                "numpy": np.__version__, "numba": numba.__version__, "torch": torch.__version__, "nice": os.nice(0)}
    require(all(stock_info[key] == value for key, value in versions.items()),
            "Stock replay must use the same host, runtime, and process priority")
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    production = args.production or output / "production.jsonl"
    environment = dict(os.environ)
    environment.setdefault("NUMBA_CACHE_DIR", str(output / "numba"))
    environment.setdefault("MPLCONFIGDIR", str(output / "matplotlib"))
    command = [sys.executable, "-B", "-m", "spf.pi_inference", "replay", "--archive", str(args.archive),
               "--model-config", str(model_config), "--checkpoint", str(checkpoint), "--audit"]
    prior = source.stat()
    if args.production is None:
        subprocess.run([*command, "--capture-config", str(args.capture_config), "--frames", str(count),
                        "--output", str(production)], cwd=ROOT, env=environment, check=True)
    negative = reject_altered_mount(command, config, output, environment)
    after = source.stat()
    require((prior.st_size, prior.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            "Archive data changed during replay")
    rows = list(comparison_rows(read_rows(production), saved_rows(paths, geometry, count), read_rows(args.stock)))
    summary = summarize(rows, count)
    projection = output / f"{args.recording}.jsonl.gz"
    with projection.open("xb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as stream:
        for row in rows:
            stream.write((stable_json(row) + "\n").encode())
    result = {
        "recording": session,
        "pairs": count,
        "seed": 0,
        "production_entry_point": "python -m spf.pi_inference replay --audit",
        "runtime": versions,
        "source": {"archive": args.archive.name, "capture_config_sha256": capture_hash, "geometry": geometry},
        "model": {key: manifest[key]["sha256"] for key in ("config", "checkpoint")},
        "historical_inputs": identities,
        "stock_trace_sha256": stock_hash,
        "stock_resamplings": stock_info["counters"]["resamplings"],
        "production_trace_sha256": hash_file(production),
        "projection_sha256": hash_file(projection),
        "comparison": summary,
        "altered_mount_control": negative,
    }
    destination = output / f"{args.recording}.json"
    with destination.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    require(summary["passed"], f"Production parity mismatch. See {destination}.")
    print(f"{args.recording.upper()} matched the original on {count} pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("compare")
    run.add_argument("recording", choices=SESSIONS)
    for name in ("archive", "capture-config", "history", "model", "stock", "out"):
        run.add_argument(f"--{name}", type=lambda path: Path(path).absolute(), required=True)
    run.add_argument("--production", type=lambda path: Path(path).absolute(),
                     help="Compare an independently run production replay")
    published = modes.add_parser("verify-published")
    published.add_argument("--directory", type=Path, default=HERE)
    args = parser.parse_args()
    if args.mode == "verify-published":
        verify_published(args.directory)
    else:
        require(os.nice(0) == 19, "Run the recorded-data replay at nice +19")
        compare(args)


if __name__ == "__main__":
    main()
