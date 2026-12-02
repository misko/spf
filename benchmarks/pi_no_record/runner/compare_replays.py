"""Check exact archived inputs, rendered features, likelihoods, phase and PF."""

import argparse
import json
from pathlib import Path

import numpy as np


def exact(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def frames(path):
    rows = [json.loads(line) for line in (path / "frames.jsonl").read_text().splitlines()]
    for index, row in enumerate(rows):
        if row["frame"] != index or row["status"] != "ok":
            raise ValueError(f"Bad frame {index} in {path}: {row}")
    return rows


def array_fields(rows):
    return {
        "frame_indices": np.array([row["frame"] for row in rows], dtype=np.int64),
        "source_indices": np.array([[r["source_index"] for r in row["radios"]] for row in rows], dtype=np.int64),
        "source_timestamps": np.array(
            [[r["source_timestamp_s"] for r in row["radios"]] for row in rows], dtype=np.float64,
        ),
        "single_both": np.array([row["single_likelihoods"] for row in rows], dtype=np.float32),
        "north_both": np.array([row["paired_likelihoods"] for row in rows], dtype=np.float32),
        "live_mean": np.array([row["mean"] for row in rows], dtype=np.float64).reshape(len(rows), 2),
        "live_variance": np.array([row["variance"] for row in rows], dtype=np.float64).reshape(len(rows), 2),
    }


def consult_archived_control(arrays, render_fields, guarded):
    with np.load(guarded / "paced_guarded2.npz", allow_pickle=False) as ref:
        count = min(len(arrays["frame_indices"]), len(ref["frame_indices"]))
        observed = {
            key: exact(value[:count], ref[key][:count]) for key, value in arrays.items() if key in ref
        }
        observed["craft_single"] = exact(arrays["craft_single"][:count], ref["single_both"][:count])
    guarded_render = json.loads((guarded / "audit_guarded2.json").read_text())["rows"]
    n_render = min(len(guarded_render), len(render_fields[0]))
    observed["rendered_fields"] = all(
        render_fields[ridx][index] == guarded_render[index][f"r{ridx}_rendered"]
        for ridx in range(2) for index in range(n_render)
    )
    return {"pairs_compared": count, "rendered_pairs_compared": n_render, "exact": observed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--guarded", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    baseline_arrays = baseline_hashes = None
    details = []
    for path in args.runs:
        rows = frames(path)
        arrays = array_fields(rows)
        render_fields = json.loads((path / "rendered_fields.json").read_text())
        with np.load(path / "craft_likelihoods.npz", allow_pickle=False) as craft:
            arrays["craft_single"] = craft["single"]
            arrays["craft_both"] = craft["paired"]
        hashes = {
            "all_rendered_fields": render_fields,
            "all_model_input_and_output_digests": [
                [row["model_input_sha256"], row["model_output_sha256"]] for row in rows
            ],
            **{
                "all_" + key: [[r[key] for r in row["radios"]] for row in rows]
                for key in ("source_metadata_sha256", "iq_sha256", "phase_sha256", "archived_phase_sha256")
            },
        }
        if baseline_arrays is None:
            baseline_arrays, baseline_hashes = arrays, hashes
        matches = {
            **{name: exact(value, baseline_arrays[name]) for name, value in arrays.items()},
            **{name: value == baseline_hashes[name] for name, value in hashes.items()},
        }
        summary = json.loads((path / "summary.json").read_text())
        details.append({
            "path": str(path), "frames": len(rows),
            "same_pi_archived_control": consult_archived_control(arrays, render_fields, args.guarded),
            "matches_first_run": matches, "verified_recorded_iq_arrays": summary.get("verified_recorded_iq_arrays"),
            "verified_recorded_metadata_fields": summary.get("verified_recorded_metadata", {}),
        })
    passed = all(
        all(run["matches_first_run"].values())
        and all(run["same_pi_archived_control"]["exact"].values())
        and run["verified_recorded_iq_arrays"] == 2 * run["frames"]
        for run in details
    )
    args.out.write_text(json.dumps({"passed": passed, "runs": details}, indent=2) + "\n")
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
