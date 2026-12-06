"""Run an optional collector-copy experiment through the frozen one-block runner."""

import argparse
from hashlib import file_digest
from pathlib import Path
import sys

from run_capacity3 import load_runner


def configure(base, collector_mode):
    collector_path = Path(__file__).resolve().parents[1] / "cpu" / "collector.py"
    metadata = {"collector_mode": collector_mode}
    if collector_mode == "owned-iq":
        with collector_path.open("rb") as source:
            metadata["collector_sha256"] = file_digest(source, "sha256").hexdigest()

    class Evidence(base.Evidence):
        def emit(self, event, **details):
            if event == "run_start":
                details.update(metadata)
            super().emit(event, **details)

    def configure_frozen_live(armed, live):
        if collector_mode == "owned-iq":
            collector = armed.load_module("oneblock_collector", collector_path)
            live.benchmark = collector.with_owned_iq_collector(live, live.benchmark)
        write_original = live.write_json

        def write_json(path, value):
            if path.name in {"live_admission.json", "summary.json"}:
                value = dict(value, oneblock_trial=dict(value["oneblock_trial"], **metadata))
            write_original(path, value)

        live.write_json = write_json

    # Extend the loaded job-local modules after their existing hash checks.
    load_handoff = base.load_handoff_runner

    def handoff_loader(path):
        handoff = load_handoff(path)
        load_armed = handoff.load_armed_runner

        def armed_loader(armed_path):
            armed = load_armed(armed_path)
            load_inputs = armed.load_frozen_inputs

            def live_loader(runner_path, decoder_path):
                live, prepare_decoder = load_inputs(runner_path, decoder_path)
                configure_frozen_live(armed, live)
                return live, prepare_decoder

            armed.load_frozen_inputs = live_loader
            return armed

        handoff.load_armed_runner = armed_loader
        return handoff

    base.load_handoff_runner = handoff_loader
    base.Evidence = Evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--collector-mode", choices=("frozen", "owned-iq"), default="frozen")
    parser.add_argument("--downstream-capacity", choices=(2, 3), type=int, default=2)
    options, live_args = parser.parse_known_args()
    base = load_runner()
    base.PAIR_CAPACITY = options.downstream_capacity
    if "--help" in live_args or "-h" in live_args:
        parser.print_help()
    live_options, _ = base.parse_options(live_args)
    if options.collector_mode == "owned-iq" and (live_options.mode != "pf" or live_options.record):
        parser.error("owned-iq collector requires PF mode with recording off")
    configure(base, options.collector_mode)
    sys.argv[1:] = live_args
    base.main()


if __name__ == "__main__":
    main()
