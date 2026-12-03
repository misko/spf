"""Fingerprint the Pi sources, frozen inputs, and Python environment read-only."""

import errno
from hashlib import file_digest, sha256
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import stat
import subprocess
import sys


JOB = Path(__file__).resolve().parents[1]
FROZEN = JOB.parent / "2026_11_28_fp32_paired_100k"
PROMOTION = JOB.parent / "2026_11_29_dsp_promotion"
PRIOR_LIVE = JOB.parent / "2026_12_01_live_dual_usb"
CHECKOUT = Path("/home/pi/spf")
VENV = Path("/home/pi/spf-virtualenv")
FROZEN_INPUTS = (
    "input/capture.yaml", "input/capture.zarr/data.mdb", "model/config.yml",
    "model/checkpoint_e1_s100000.pth", "reference/native.json", "reference/native.npz",
    "reference/comparison.npz", "source.tar",
)


def file_identity(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def sparse_identity(path, size):
    digest = sha256()
    with path.open("rb") as source:
        fd = source.fileno()
        offset = 0
        while offset < size:
            try:
                start = os.lseek(fd, offset, os.SEEK_DATA)
            except OSError as error:
                if error.errno == errno.ENXIO:
                    break
                raise
            end = os.lseek(fd, start, os.SEEK_HOLE)
            digest.update(f"{start}:{end}\n".encode())
            for position in range(start, end, 1024 * 1024):
                length = min(1024 * 1024, end - position)
                data = os.pread(fd, length, position)
                if len(data) != length:
                    raise RuntimeError(f"Short read while fingerprinting {path}")
                digest.update(data)
            offset = end
    return ["sparse-file", size, digest.hexdigest()]


def tree_identity(root):
    if not root.is_dir():
        raise FileNotFoundError(root)
    digest = sha256()
    files = symlinks = 0
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode):
            content = ["symlink", os.readlink(path)]
            symlinks += 1
        elif stat.S_ISREG(info.st_mode):
            if info.st_blocks * 512 < info.st_size // 2:
                content = sparse_identity(path, info.st_size)
            else:
                content = ["file", file_identity(path)]
            files += 1
        else:
            continue
        record = [path.relative_to(root).as_posix(), info.st_mode, *content]
        digest.update((json.dumps(record, separators=(",", ":")) + "\n").encode())
    return dict(sha256=digest.hexdigest(), files=files, symlinks=symlinks)


def git_read(*args):
    return subprocess.check_output(("git", "-C", str(CHECKOUT), *args),
                                   env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"), text=True).rstrip("\n")


def main():
    expected_path = JOB / "results/preservation_before.json"
    result = dict(
        python=sys.version,
        interpreter=str(Path(sys.executable).resolve()),
        interpreter_sha256=file_identity(Path(sys.executable).resolve()),
        virtualenv=str(VENV),
        environment=tree_identity(VENV),
        packages=sorted((d.metadata["Name"], d.version) for d in distributions()),
        frozen_inputs={name: file_identity(FROZEN / name) for name in FROZEN_INPUTS},
        frozen_bundle=tree_identity(FROZEN),
        promoted_source=tree_identity(PROMOTION / "promoted"),
        reference_source=tree_identity(PROMOTION / "baseline"),
        previous_live_runner=tree_identity(PRIOR_LIVE / "probes"),
        previous_live_evidence_manifest=file_identity(PRIOR_LIVE / "raw/remote_evidence.sha256"),
        checkout_source=tree_identity(CHECKOUT / "spf"),
        checkout_model_configs=tree_identity(CHECKOUT / "model_configs"),
        checkout_index=file_identity(CHECKOUT / ".git/index"),
        checkout_revision=git_read("rev-parse", "HEAD"),
        checkout_status=git_read("status", "--porcelain=1", "--untracked-files=normal"),
        governor=Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip(),
    )
    if sys.argv[1] == "after":
        baseline = json.loads(expected_path.read_text())
        mismatches = [key for key in result if json.loads(json.dumps(result[key])) != baseline[key]]
        result["matches_before"] = not mismatches
        result["mismatches"] = mismatches
    print(json.dumps(result, indent=2))
    if result.get("mismatches"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
