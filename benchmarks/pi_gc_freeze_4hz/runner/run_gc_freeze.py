"""Compare automatic GC with and without a post-warmup frozen generation."""

import argparse
from array import array
import gc
import json
from pathlib import Path
import sys
from threading import get_native_id
from time import monotonic_ns, thread_time_ns
from unittest.mock import patch


CAPACITY = 1024
FIELDS = ("start_ns", "stop_ns", "start_thread_cpu_ns", "stop_thread_cpu_ns", "native_tid",
          "stop_native_tid", "collected", "uncollectable")
WARMUP_PAIRS = 8


def gc_state():
    state = dict(at_ns=monotonic_ns(), count=gc.get_count(), threshold=gc.get_threshold(),
                 stats=gc.get_stats(), enabled=gc.isenabled(), freeze_count=gc.get_freeze_count())
    with open("/proc/self/status") as status:
        state["memory_kib"] = {
            name: int(rest.split()[0]) for name, _, rest in (line.partition(":") for line in status)
            if name in {"VmRSS", "RssAnon", "VmHWM"}
        }
    return state


class GcTrial:
    def __init__(self, mode):
        self.mode = mode
        self.buffer = array("Q", [0]) * (CAPACITY * len(FIELDS))
        self.started = self.stopped = 0
        self.attached = self.must_unfreeze = False
        self.data = dict(mode=mode, clock="time.monotonic_ns", thread_clock="time.thread_time_ns",
                         main_native_tid=get_native_id(), warmup=None, normalization=None,
                         before_collect=None, freeze=None, before_measured=None, attached_ns=None,
                         measured=None, detached_ns=None, after_measured=None, unfreeze=None,
                         after_cleanup=None)

    def observe(self, phase, info):
        if info["generation"] != 2:
            return
        if phase == "start":
            if self.started < CAPACITY:
                index = self.started * len(FIELDS)
                self.buffer[index + 4] = get_native_id()
                self.buffer[index + 2] = thread_time_ns()
                self.buffer[index] = monotonic_ns()
            self.started += 1
        else:
            wall_end = monotonic_ns()
            cpu_end = thread_time_ns()
            if self.stopped < CAPACITY:
                index = self.stopped * len(FIELDS)
                self.buffer[index + 1] = wall_end
                self.buffer[index + 3] = cpu_end
                self.buffer[index + 5] = get_native_id()
                self.buffer[index + 6] = info["collected"]
                self.buffer[index + 7] = info["uncollectable"]
            self.stopped += 1

    def normalize_after_warmup(self):
        warmup = self.data["warmup"]
        if warmup is None or warmup["completed"] != WARMUP_PAIRS or warmup["drained_ns"] is None:
            raise RuntimeError(f"GC policy requires {WARMUP_PAIRS} completed and drained warmup pairs")
        before = self.data["before_collect"] = gc_state()
        if not before["enabled"] or before["freeze_count"]:
            raise RuntimeError("GC policy requires automatic GC and an empty frozen generation")

        collect_start = monotonic_ns()
        collected = gc.collect(2)
        collect_stop = monotonic_ns()
        if self.mode == "freeze":
            self.must_unfreeze = True
            freeze_start = monotonic_ns()
            gc.freeze()
            self.data["freeze"] = dict(start_ns=freeze_start, stop_ns=monotonic_ns())
        self.data["normalization"] = dict(start_ns=collect_start, stop_ns=collect_stop, collected=collected)

    def begin_measured(self):
        if self.data["normalization"] is None:
            raise RuntimeError("Measured window opened before post-warmup GC normalization")
        self.data["before_measured"] = gc_state()
        self.data["attached_ns"] = monotonic_ns()
        gc.callbacks.append(self.observe)
        self.attached = True

    def end_measured(self):
        try:
            try:
                if self.attached:
                    gc.callbacks.remove(self.observe)
                    self.attached = False
                    self.data["detached_ns"] = monotonic_ns()
                    self.data["after_measured"] = gc_state()
            finally:
                if self.must_unfreeze:
                    start = monotonic_ns()
                    gc.unfreeze()
                    self.must_unfreeze = False
                    self.data["unfreeze"] = dict(start_ns=start, stop_ns=monotonic_ns())
        finally:
            if self.data["normalization"] is not None and self.data["after_cleanup"] is None:
                self.data["after_cleanup"] = gc_state()

    def window_type(self, window_type):
        trial = self

        class Window(window_type):
            def start(self):
                if self.name == "measured":
                    trial.begin_measured()
                super().start()

            def close(self, error=None):
                try:
                    super().close(error)
                finally:
                    if trial.data[self.name] is None:
                        trial.data[self.name] = dict(
                            completed=self.completed, start_ns=getattr(self, "start_ns", None),
                            drained_ns=self.drained_ns, clock_closed_ns=self.clock_closed_ns,
                            closed_ns=monotonic_ns(),
                        )
                    if self.name == "measured":
                        trial.end_measured()
                if self.name == "warmup" and error is None:
                    # The measured Window, its queues, and its clock thread are created next.
                    trial.normalize_after_warmup()

        return Window

    def write(self, destination, run_succeeded):
        width = len(FIELDS)
        generation2 = dict(capacity=CAPACITY, started=self.started, stopped=self.stopped, fields=FIELDS,
                           records=[list(self.buffer[index:index + width])
                                    for index in range(0, min(self.started, CAPACITY) * width, width)])
        with destination.open("x") as stream:
            json.dump(dict(self.data, generation2=generation2, run_succeeded=run_succeeded), stream, indent=2)
            stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--gc-mode", choices=("control", "freeze"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args, live_args = parser.parse_known_args()

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "collector"))
    import run_live

    trial = GcTrial(args.gc_mode)
    configure_collector = run_live.run_collector.configure

    def configure(base, collector_mode):
        options, _ = base.parse_options()
        if (options.mode != "pf" or options.record or options.describe or options.audit_queues
                or options.stalls or options.warmup != WARMUP_PAIRS or options.snapshot_mode != "inference"):
            parser.error("GC comparison requires eight quiet warmup pairs and live inference with recording off")
        configure_collector(base, collector_mode)
        window_type = base.window_type

        def window_factory(*window_args, **window_kwargs):
            return trial.window_type(window_type(*window_args, **window_kwargs))

        base.window_type = window_factory

    run_succeeded = False
    try:
        with patch.object(run_live.run_collector, "configure", configure), patch.object(
            sys, "argv", [sys.argv[0], "--out", str(args.out), *live_args, "--collector-mode", "owned-iq"],
        ):
            run_live.main()
        run_succeeded = True
    finally:
        trial.end_measured()
        if args.out.is_dir() and trial.data["before_collect"] is not None:
            trial.write(args.out / "gc_freeze.json", run_succeeded)


if __name__ == "__main__":
    main()
