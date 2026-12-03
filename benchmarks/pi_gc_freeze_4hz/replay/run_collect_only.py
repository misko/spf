"""Run the audited owned-IQ replay with one collection and no freeze."""

import argparse
import json
from pathlib import Path
import shlex
import sys
from unittest.mock import patch

import run_recorded
from verify_recorded import RECORDED_RUNNER, file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze-command", type=Path, required=True)
    parser.add_argument("--out", type=lambda value: Path(value).resolve(), required=True)
    args = parser.parse_args()
    command = shlex.split(args.freeze_command.read_text())
    expected = Path(run_recorded.__file__)
    if (command[:3] != ["taskset", "-c", "0-3"] or command[4:6] != ["-B", "-u"]
            or Path(command[6]).name != expected.name or file_hash(expected) != RECORDED_RUNNER):
        parser.error("Use the command and runner from the recorded freeze replay")
    flags = dict(zip(command[7::2], command[8::2], strict=True))
    if len(flags) != len(command[7::2]) or flags.get("--case") != "freeze" or args.out.name != "freeze":
        parser.error("The reference must be the owned-IQ freeze command, with new output named freeze")
    flags["--out"] = str(args.out)
    launch = [str(expected), *(value for flag in flags.items() for value in flag)]
    load = run_recorded.load_component

    def load_control(name, path):
        component = load(name, path)
        if name == "gc-adapter":
            trial = component.GcTrial

            def select_control(mode):
                if mode != "freeze":
                    raise RuntimeError("The matched replay must use the owned-IQ and trim path")
                return trial("control")

            component.GcTrial = select_control
        return component

    with patch.object(run_recorded, "load_component", load_control), patch.object(sys, "argv", launch):
        run_recorded.main()
    identity = dict(
        mode="control", wrapper_sha256=file_hash(Path(__file__)), runner_sha256=RECORDED_RUNNER,
        reference_command_sha256=file_hash(args.freeze_command),
    )
    (args.out / "collect_only.json").write_text(json.dumps(identity, indent=2) + "\n")


if __name__ == "__main__":
    main()
