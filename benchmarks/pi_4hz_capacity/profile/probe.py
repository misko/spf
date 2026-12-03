"""Add acquisition-only wall and thread CPU markers to the frozen admission runner."""

from functools import wraps
from hashlib import sha256
import json
from pathlib import Path
import sys
from threading import get_native_id, local
from time import monotonic_ns, thread_time_ns

import adi
from adi.compat import compat_libiio_v0_rx
import iio


CAPTURE_MARKS = (
    ("start_ns = NOW()", "receiver_enter"),
    ("refill_ns = NOW()", "pyadi_rx_done"),
    ("metadata_done_ns = NOW()", "metadata_done"),
    ("buffer_destroyed_ns = NOW()", "destroy_done"),
    ("if (buffer.signal_matrix.shape", "legacy_buffer_done"),
    ("prepared_ns = NOW()", "validation_done"),
    ("snapshot_ns = NOW()", "snapshot_done"),
)


def instrument_runner(path):
    """Insert observations around existing statements, preserving the capture logic."""
    source = path.read_text()
    begin = source.index("    def capture(self):")
    end = source.index("\n\ndef benchmark(", begin)
    capture = source[begin:end].splitlines(keepends=True)
    for prefix, name in CAPTURE_MARKS:
        indexes = [index for index, line in enumerate(capture) if line.lstrip().startswith(prefix)]
        if len(indexes) != 1:
            raise RuntimeError(f"Unexpected frozen capture boundary {prefix!r}")
        index = indexes[0]
        line = capture[index]
        indent = line[:len(line) - len(line.lstrip())]
        capture.insert(index, f"{indent}_profile_mark({name!r})\n")
    return source[:begin] + "".join(capture) + source[end:]


def run(runner, output):
    active = local()
    captures = []

    def stamp():
        return [monotonic_ns(), thread_time_ns()]

    def mark(name):
        active.capture["marks"][name] = stamp()

    def wrap(owner, attribute, label, record_result=False):
        original = getattr(owner, attribute)

        @wraps(original)
        def measured(*args, **kwargs):
            capture = getattr(active, "capture", None)
            if capture is None:
                return original(*args, **kwargs)
            begin = stamp()
            result = None
            try:
                result = original(*args, **kwargs)
                return result
            finally:
                end = stamp()
                returned = result if record_result else None
                capture["spans"].append([label, begin, end, returned])

        setattr(owner, attribute, measured)

    for owner, attribute, label, record_result in (
        (iio, "_create_buffer", "iio_create", False),
        (iio, "_buffer_refill", "iio_refill", True),
        (iio, "_buffer_destroy", "iio_destroy", False),
        (iio, "_c_read", "iio_channel_read", True),
        (iio, "_c_read_attr", "iio_channel_attr_read", True),
        (iio.Channel, "read", "python_channel_read", False),
        (compat_libiio_v0_rx, "_rx_init_channels", "pyadi_init_channels", False),
        (compat_libiio_v0_rx, "_rx_buffered_data", "pyadi_buffered", False),
    ):
        wrap(owner, attribute, label, record_result)

    namespace = {"__name__": "profiled_runner", "__file__": str(runner), "_profile_mark": mark}
    sys.path.insert(0, str(runner.parent))
    source = instrument_runner(runner)
    exec(compile(source, str(runner), "exec"), namespace)
    receiver_class = namespace["Receiver"]
    original_capture = receiver_class.capture

    @wraps(original_capture)
    def capture(self):
        record = {"uri": self.identity["uri"], "tid": get_native_id(), "marks": {}, "spans": []}
        active.capture = record
        try:
            snapshot, metadata = original_capture(self)
            record["iq_sha256"] = metadata["iq_sha256"]
            record["receiver_start_ns"] = metadata["start_ns"]
            return snapshot, metadata
        finally:
            record["marks"]["receiver_exit"] = stamp()
            active.capture = None
            captures.append(record)

    receiver_class.capture = capture

    def save():
        def digest(path):
            return sha256(Path(path).read_bytes()).hexdigest()

        evidence = {
            "runner_sha256": digest(runner),
            "probe_sha256": digest(__file__),
            "binding_sha256": {name: digest(module.__file__) for name, module in (
                ("adi", adi), ("iio", iio), ("adi.compat", sys.modules["adi.compat"]),
                ("adi.rx_tx", sys.modules["adi.rx_tx"]),
            )},
            "capture_clocks": ["CLOCK_MONOTONIC", "CLOCK_THREAD_CPUTIME_ID"],
            "captures": captures,
        }
        with output.open("x") as stream:
            json.dump(evidence, stream)
            stream.write("\n")

    try:
        namespace["main"]()
    finally:
        save()


if __name__ == "__main__":
    runner_path, output_path = (Path(value).resolve() for value in sys.argv[1:3])
    sys.argv = [str(runner_path), *sys.argv[3:]]
    run(runner_path, output_path)
