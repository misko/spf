"""Run the frozen trim policy with either collector on the same live path."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runner"))
import run_capacity3
import run_collector
import run_trim


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--collector-mode", choices=("frozen", "owned-iq"), required=True)
    args, live_args = parser.parse_known_args()
    load_runner = run_capacity3.load_runner

    def load_with_collector():
        base = load_runner()
        run_collector.configure(base, args.collector_mode)
        return base

    with patch.object(run_capacity3, "load_runner", load_with_collector), patch.object(
        sys, "argv", [sys.argv[0], *live_args],
    ):
        run_trim.main()


if __name__ == "__main__":
    main()
