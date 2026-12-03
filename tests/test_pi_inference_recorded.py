import runpy
from pathlib import Path

import pytest


REPLAY = Path(__file__).resolve().parents[1] / "benchmarks/pi_gc_freeze_4hz/production_replay"
VERIFIER = runpy.run_path(str(REPLAY / "verify.py"))


def test_published_recorded_session_comparisons():
    VERIFIER["verify_published"](REPLAY)


def test_first_pf_variance_mismatch_names_recorded_frame():
    rows = list(VERIFIER["read_rows"](REPLAY / "ro1.jsonl.gz"))
    changed = rows[43]
    expected = changed["expected"]["pf_variance"]
    changed["production"]["pf_variance"] = "0" * 64

    verdict = VERIFIER["summarize"](rows, 128)

    assert not verdict["passed"]
    assert verdict["matching_frames"]["pf_variance"] == 127
    assert verdict["first_mismatch"] == {
        "frame": 43, "field": "pf_variance", "expected": expected, "actual": "0" * 64,
    }


def test_missing_recorded_frame_is_rejected():
    rows = list(VERIFIER["read_rows"](REPLAY / "ro1.jsonl.gz"))

    with pytest.raises(ValueError, match="Expected 128 frames, checked 127"):
        VERIFIER["summarize"](rows[:-1], 128)
