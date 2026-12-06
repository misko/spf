"""Compare outputs to the matching prefix of the frozen overlap replay."""

import argparse
import json
from pathlib import Path
import re

import numpy as np

from compare_replays import array_fields, exact, frames


RADIO_DIGESTS = ("iq_sha256", "phase_sha256", "archived_phase_sha256")
AUDIT_MODEL_DIGESTS = ("model_input_sha256", "model_output_sha256", "north_likelihood_sha256")
SHA256 = re.compile(r"[0-9a-f]{64}")


def digest(value):
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def digest_map(value):
    return isinstance(value, dict) and bool(value) and all(digest(item) for item in value.values())


def field_map(value):
    return isinstance(value, dict) and bool(value) and all(
        isinstance(item, list) and (item == ["NoneType"] or (
            len(item) == 4 and isinstance(item[0], str) and isinstance(item[1], str)
            and isinstance(item[2], list) and all(isinstance(size, int) and size >= 0 for size in item[2])
            and digest(item[3])
        ))
        for item in value.values()
    )


def compare(golden, candidate, require_audit):
    reference = frames(golden)
    test = frames(candidate)
    count = len(test)
    if not 0 < count <= len(reference):
        raise ValueError("The candidate length must be positive and within the golden replay")
    if require_audit and count != 72:
        raise ValueError(f"A full audit requires 72 pairs, found {count}")
    reference = reference[:count]
    if any(len(row["radios"]) != 2 for row in (*reference, *test)):
        raise ValueError("Expected exactly two receivers on every row")
    expected = array_fields(reference)
    matches = {name: exact(value, expected[name]) for name, value in array_fields(test).items()}
    radio_digests = (*RADIO_DIGESTS, "source_metadata_sha256") if require_audit else RADIO_DIGESTS
    for name in radio_digests:
        validate = field_map if name == "source_metadata_sha256" else digest
        matches[name] = all(
            validate(right.get(name)) and left.get(name) == right[name]
            for a, b in zip(reference, test, strict=True)
            for left, right in zip(a["radios"], b["radios"], strict=True)
        )
    for name in AUDIT_MODEL_DIGESTS:
        if require_audit or any(name in row for row in test):
            validate = digest if name == "north_likelihood_sha256" else digest_map
            matches[name] = all(
                validate(b.get(name)) and a.get(name) == b[name]
                for a, b in zip(reference, test, strict=True)
            )
    if (candidate / "rendered_fields.json").exists():
        before = json.loads((golden / "rendered_fields.json").read_text())
        after = json.loads((candidate / "rendered_fields.json").read_text())
        matches["rendered_fields"] = (
            len(before) == len(after) == 2
            and all(before[ridx][:count] == after[ridx] and all(map(field_map, after[ridx])) for ridx in range(2))
        )
    if (candidate / "craft_likelihoods.npz").exists():
        with (
            np.load(golden / "craft_likelihoods.npz", allow_pickle=False) as a,
            np.load(candidate / "craft_likelihoods.npz", allow_pickle=False) as b,
        ):
            for name in ("single", "paired"):
                matches[f"craft_{name}"] = exact(a[name][:count], b[name])
    summary_a = json.loads((golden / "summary.json").read_text())
    summary_b = json.loads((candidate / "summary.json").read_text())
    matches.update(
        input_identity=summary_a["verified_input_sha256"] == summary_b["verified_input_sha256"],
        steering_identity=summary_a["steering_sha256"] == summary_b["steering_sha256"],
        audit_artifacts=not require_audit or all(name in matches for name in (
            "rendered_fields", "craft_single", "craft_paired",
        )),
    )
    return dict(candidate=str(candidate), golden=str(golden), pairs=count,
                audit_required=require_audit, exact=matches, passed=all(matches.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("golden", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--require-audit", action="store_true")
    args = parser.parse_args()
    result = compare(args.golden, args.candidate, args.require_audit)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
