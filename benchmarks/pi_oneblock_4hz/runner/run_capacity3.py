"""Run the frozen one-block candidate with three bounded downstream slots."""

from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


BASE_RUNNER_SHA256 = "6073f5e6ec2ef9a8a824e9d3d40d9b467d8f38687d20f6935826905b63ca542f"


def load_runner():
    path = Path(__file__).resolve().with_name("run.py")
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != BASE_RUNNER_SHA256:
        raise RuntimeError(f"Frozen one-block runner hash changed: {path}")
    spec = spec_from_file_location("frozen_oneblock_runner", path)
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.PAIR_CAPACITY = 3
    return runner


if __name__ == "__main__":
    load_runner().main()
