"""Fingerprint the files used by this benchmark and verify before/after identity."""

import json
from pathlib import Path
import sys

from preservation import CHECKOUT, FROZEN, FROZEN_INPUTS, VENV, file_identity, git_read, tree_identity


def main():
    phase, buffer, armed, handoff, source = sys.argv[1:]
    expected = Path("results/preservation_before.json")
    protected_files = (
        *(FROZEN / name for name in FROZEN_INPUTS),
        *(Path(buffer) / "probes" / name for name in ("live.py", "capture.py", "admission.py", "queue_adapter.py")),
        Path(buffer) / "decoder/__init__.py",
        Path(armed) / "runner/run.py",
        Path(handoff) / "runner/run.py",
        Path(handoff) / "probes/usb_observer.so",
        Path(handoff) / "probes/watch_job.py",
        CHECKOUT / ".git/index",
        Path(sys.executable).resolve(),
    )
    result = dict(
        files={str(path): file_identity(path) for path in protected_files},
        trees={str(path): tree_identity(path) for path in (Path(source), CHECKOUT / "spf", CHECKOUT / "model_configs", VENV)},
        checkout_revision=git_read("rev-parse", "HEAD"),
        checkout_status=git_read("status", "--porcelain=1", "--untracked-files=normal"),
        governor=Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip(),
    )
    if phase == "after":
        prior = json.loads(expected.read_text())
        result["mismatches"] = [key for key in result if result[key] != prior[key]]
        result["matches_before"] = not result["mismatches"]
    print(json.dumps(result, indent=2))
    return int(bool(result.get("mismatches")))


if __name__ == "__main__":
    raise SystemExit(main())
