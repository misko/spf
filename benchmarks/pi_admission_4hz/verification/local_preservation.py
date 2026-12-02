"""Check the workspace outside this benchmark against its preflight snapshot."""

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import stat
import subprocess


HERE = Path(__file__).resolve().parent
BENCHMARK = HERE.parent
ROOT = BENCHMARK.parents[1]
BASELINE = HERE / "local_before.json"


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=ROOT)


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def git_paths(*args):
    return {ROOT / os.fsdecode(name) for name in git(*args, "-z").split(b"\0") if name}


def protected_paths():
    paths = git_paths("ls-files", "--cached") | git_paths("ls-files", "--others", "--exclude-standard")
    for directory in (ROOT / "benchmarks", ROOT / "rca"):
        paths.update(path for path in directory.rglob("*") if path.is_file() or path.is_symlink())
    return sorted(path for path in paths if not path.is_relative_to(BENCHMARK))


def describe_path(path):
    try:
        mode = path.lstat().st_mode
    except FileNotFoundError:
        return {"kind": "missing"}
    if stat.S_ISLNK(mode):
        return {"kind": "symlink", "sha256": sha256(os.fsencode(path.readlink())).hexdigest()}
    if stat.S_ISREG(mode):
        return {"kind": "file", "mode": stat.S_IMODE(mode), "sha256": hash_file(path)}
    return {"kind": "other", "mode": mode}


def repo_state():
    index = ROOT / os.fsdecode(git("rev-parse", "--git-path", "index").rstrip(b"\n"))
    return {
        "head": git("rev-parse", "HEAD").decode().strip(),
        "index_file_sha256": hash_file(index),
        "index_entries_sha256": sha256(git("ls-files", "--stage", "-z")).hexdigest(),
        "paths": {str(path.relative_to(ROOT)): describe_path(path) for path in protected_paths()},
    }


def capture():
    state = repo_state()
    with BASELINE.open("x") as stream:
        json.dump({"captured_utc": datetime.now(timezone.utc).isoformat(), **state}, stream, indent=2)
        stream.write("\n")
    return {"workspace_paths": len(state["paths"]), "head": state["head"]}


def verify():
    before = json.loads(BASELINE.read_text())
    state = repo_state()
    expected, actual = before.pop("paths"), state.pop("paths")
    changed = sorted(path for path in expected.keys() & actual.keys() if expected[path] != actual[path])
    added = sorted(actual.keys() - expected.keys())
    missing = sorted(expected.keys() - actual.keys())
    result = {
        "passed": not (changed or added or missing) and all(value == before[key] for key, value in state.items()),
        "workspace_paths": len(actual),
        "unchanged_paths": len(expected) - len(changed) - len(missing),
        "changed_paths": changed,
        "added_paths": added,
        "missing_paths": missing,
        **{f"{key}_unchanged": value == before[key] for key, value in state.items()},
    }
    (HERE / "local_after.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("capture", "verify"))
    args = parser.parse_args()
    result = capture() if args.action == "capture" else verify()
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result.get("passed", True) else 1)
