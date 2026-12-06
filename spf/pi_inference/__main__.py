"""Run paired CPU bearing inference on Pi receivers or a V7 IQ archive."""

import argparse
from contextlib import contextmanager, nullcontext
import ctypes
import gc
from itertools import islice
import json
from pathlib import Path
import signal
import sys
from threading import Event
from time import monotonic_ns


WARMUP_PAIRS = 8
TRIM_INTERVAL = 64


def _frame_count(value):
    frames = int(value)
    if frames <= 0:
        raise argparse.ArgumentTypeError("expected a positive number of completed pairs")
    return frames


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model-config", required=True, type=Path, help="Checkpoint YAML")
    common.add_argument("--checkpoint", required=True, type=Path, help="Paired checkpoint for FP32 CPU execution")
    common.add_argument("--frames", type=_frame_count, help="Stop after this many completed pairs")
    common.add_argument("--output", default="-", help="Write JSON Lines to a new file or - for stdout")
    common.add_argument("--audit", action="store_true", help="Include exact source, model and filter digests")
    common.add_argument("--diagnostics", action="store_true", help="Log heap and admission statistics to stderr")
    replay = modes.add_parser("replay", parents=[common], help="Replay archived IQ without accessing radios")
    replay.add_argument("--archive", required=True, type=Path, help="V7 Zarr LMDB archive")
    replay.add_argument("--capture-config", type=Path, help="Capture YAML, if it is separate from the archive")
    live = modes.add_parser("live", parents=[common], help="Read a pair of USB receivers at 4 Hz opportunities")
    live.add_argument("--radio-config", required=True, type=Path, help="Live receiver YAML")
    heading = live.add_mutually_exclusive_group(required=True)
    heading.add_argument("--heading-deg", type=float, help="Fixed platform heading in degrees")
    heading.add_argument("--heading-file", type=Path, help="Path to the live heading JSON")
    return parser.parse_args(argv)


@contextmanager
def _signals(stop_event):
    previous = {}
    received = []

    def stop(signum, _frame):
        if not received:
            received.append(signum)
            stop_event.set()

    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, stop)
        yield received
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


class _HeapPolicy:
    """Use the qualified memory policy only in the standalone command."""

    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        self.frozen = False
        self.completed = 0
        self.trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if self.trim is not None:
            self.trim.argtypes = (ctypes.c_size_t,)
            self.trim.restype = ctypes.c_int

    def freeze(self):
        if gc.get_freeze_count() == 0:
            started = monotonic_ns()
            collected = gc.collect(2)
            gc.freeze()
            self.frozen = True
            if self.diagnostics:
                self._event(
                    "gc_freeze",
                    started,
                    collected=collected,
                    frozen=gc.get_freeze_count(),
                )

    def release(self):
        self.completed += 1
        if self.trim is not None and self.completed % TRIM_INTERVAL == 0:
            started = monotonic_ns()
            result = self.trim(0)
            if self.diagnostics:
                self._event("malloc_trim", started, completed=self.completed, result=result)

    def _event(self, event, started, **details):
        print(
            json.dumps(dict(event=event, started_ns=started, finished_ns=monotonic_ns(), **details)),
            file=sys.stderr,
            flush=True,
        )

    def close(self):
        if self.frozen:
            gc.unfreeze()

    def schedule_summary(self, phase, counts):
        if self.diagnostics:
            print(json.dumps(dict(event="admission", phase=phase, counts=counts)),
                  file=sys.stderr, flush=True)


def _pump(pairs, inference, output, *, warmup, stop_event=None, on_release=None):
    last_index = None
    for pair in pairs:
        if stop_event is not None and stop_event.is_set():
            break
        row = inference.process(pair)
        row["warmup"] = warmup
        output.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        output.flush()
        last_index = pair.index
        if on_release is not None:
            on_release()
    return last_index


def _run_replay(args, output, stop_event, heap):
    from spf.pi_inference.runtime import open_inference
    from spf.pi_inference.sources import replay_pairs

    with replay_pairs(args.archive, args.capture_config) as source:
        if args.frames is not None and args.frames > source.frame_count:
            raise ValueError(f"archive has only {source.frame_count} pairs")
        limit = source.frame_count if args.frames is None else args.frames
        warmup = min(WARMUP_PAIRS, limit)
        with open_inference(source.config, args.model_config, args.checkpoint, audit=args.audit) as inference:
            pairs = iter(source)
            _pump(islice(pairs, warmup), inference, output, warmup=True, stop_event=stop_event)
            if limit > warmup and not stop_event.is_set():
                heap.freeze()
                _pump(
                    islice(pairs, limit - warmup),
                    inference,
                    output,
                    warmup=False,
                    stop_event=stop_event,
                    on_release=heap.release,
                )


def _run_live(args, output, stop_event, heap):
    from spf.pi_inference.live import file_heading, fixed_heading, live_source, load_radio_config
    from spf.pi_inference.runtime import open_inference
    from spf.pi_inference.scheduling import scheduled_pairs

    config = load_radio_config(args.radio_config)
    heading = file_heading(args.heading_file) if args.heading_file else fixed_heading(args.heading_deg)
    warmup = WARMUP_PAIRS if args.frames is None else min(WARMUP_PAIRS, args.frames)
    with open_inference(config, args.model_config, args.checkpoint, audit=args.audit) as inference:
        if stop_event.is_set():
            return
        with live_source(config, heading) as source:
            with scheduled_pairs(
                source,
                stop_event,
                first_index=0,
                limit=warmup,
                on_summary=lambda counts: heap.schedule_summary("warmup", counts),
            ) as pairs:
                last_index = _pump(pairs, inference, output, warmup=True)
            if not stop_event.is_set() and (args.frames is None or args.frames > warmup):
                heap.freeze()
                remaining = None if args.frames is None else args.frames - warmup
                with scheduled_pairs(
                    source,
                    stop_event,
                    first_index=last_index + 1,
                    limit=remaining,
                    expire_ready=True,
                    on_release=heap.release,
                    on_summary=lambda counts: heap.schedule_summary("measured", counts),
                ) as pairs:
                    _pump(pairs, inference, output, warmup=False)


def main(argv=None):
    args = _arguments(argv)
    stop_event = Event()
    heap = _HeapPolicy(args.diagnostics)
    with _signals(stop_event) as received:
        try:
            import numba
            import torch

            numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
            torch.set_num_threads(4)
            torch.set_num_interop_threads(1)
            output = nullcontext(sys.stdout) if args.output == "-" else Path(args.output).open("x", encoding="utf-8")
            with output as stream:
                run = _run_replay if args.mode == "replay" else _run_live
                run(args, stream, stop_event, heap)
        except BrokenPipeError:
            return 1
        except (OSError, RuntimeError, ValueError) as error:
            print(f"pi_inference: {error}", file=sys.stderr)
            return 1
        finally:
            heap.close()
    return 128 + received[0] if received else 0


if __name__ == "__main__":
    raise SystemExit(main())
