"""Compare serial and concurrent snapshot preparation with paired fresh IIO capture."""

import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, fields
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
from time import monotonic_ns
from traceback import clear_frames
from unittest.mock import patch

import numpy as np


ARMED_RUNNER_SHA256 = "c24d03b7ac39fec8dcf42702149c27c8dfe7ed36c9374b21799b8c8b17e64856"
SAMPLES = 524_288
PAYLOAD_BYTES = SAMPLES * 8
SNAPSHOT_WORKERS = 2
NOW = monotonic_ns


@dataclass(frozen=True)
class DecodedCapture:
    matrix: np.ndarray
    rssi_gain: tuple[float, float, float, float]
    native_refill_ns: int
    refill_ns: int
    timestamp: float
    metadata_ns: int


@dataclass(frozen=True)
class SnapshotConfig:
    rx_theta_in_pis: float
    rx_spacing: float
    lo: int
    rf_bandwidth: int
    gain_control_modes: tuple[str, ...]


def prepare_snapshot(runner, capture, config, receiver_index):
    matrix, rssi_gain = capture.matrix, capture.rssi_gain
    buffer = runner._legacy_rx_buffer(matrix, rssi_gain[:2], rssi_gain[2:])
    if buffer.signal_matrix.shape != (2, SAMPLES) or buffer.signal_matrix.dtype != np.complex64:
        raise RuntimeError(f"Unexpected IQ shape or dtype on receiver {receiver_index}")
    if not np.isfinite(buffer.signal_matrix).all() or not np.isfinite(rssi_gain).all():
        raise RuntimeError("Nonfinite IQ, RSSI or gain")
    for channel in buffer.signal_matrix:
        if np.ptp(channel.real) == 0 or np.ptp(channel.imag) == 0:
            raise RuntimeError(f"Constant IQ component on receiver {receiver_index}")
    prepared_ns = NOW()
    snapshot = runner.DataSnapshotV7(
        **{field.name: getattr(buffer, field.name) for field in fields(runner.DataSnapshotV7)
           if hasattr(buffer, field.name) and field.name != "requested_gain_modes"},
        system_timestamp=capture.timestamp,
        rx_theta_in_pis=config.rx_theta_in_pis,
        rx_spacing=config.rx_spacing,
        rx_lo=config.lo,
        rx_bandwidth=config.rf_bandwidth,
        avg_phase_diff=runner.get_avg_phase_fast2(buffer.signal_matrix),
        requested_gain_modes=tuple(config.gain_control_modes),
    )
    snapshot_ns = NOW()
    return snapshot, dict(
        prepared_ns=prepared_ns, snapshot_ns=snapshot_ns,
        iq_sha256=runner.digest(snapshot.signal_matrix), complex64_bytes=snapshot.signal_matrix.nbytes,
        transport_iq_bytes=PAYLOAD_BYTES, rssis=snapshot.rssis.tolist(), gains=snapshot.gains.tolist(),
        hardware_sample_time_valid=snapshot.sample_time_valid,
    )


def prepare_traced(runner, capture, config, generation, native_identity):
    identity = dict(native_identity, iq_array_id=id(capture.matrix))
    generation.emit("snapshot_prepare_begin", **identity)
    try:
        snapshot, timing = prepare_snapshot(runner, capture, config, native_identity["receiver"])
    except BaseException as error:
        generation.emit("snapshot_prepare_end", **identity, status="error", error=repr(error))
        raise
    generation.emit("snapshot_prepare_end", **identity, status="ok")
    generation.emit("snapshot_ready", **identity, iq_sha256=timing["iq_sha256"],
                    complex64_bytes=timing["complex64_bytes"], snapshot_ns=timing["snapshot_ns"])
    return snapshot, timing


def receiver_type(armed, runner, prepare_decoder, evidence, snapshot_executor=None):
    class Receiver(armed.receiver_type(runner, prepare_decoder, evidence)):
        def capture(self, generation):
            start_ns = NOW()
            future = None
            try:
                try:
                    with self.capture_lock:
                        if self.closing.is_set():
                            raise CancelledError()
                        try:
                            matrix, rssi_gain, native_refill_ns, refill_ns, timestamp, metadata_ns = (
                                self._native_capture(generation)
                            )
                            if (type(matrix) is not np.ndarray or not matrix.flags.owndata
                                    or not matrix.flags.c_contiguous or matrix.base is not None
                                    or matrix.dtype != np.complex64 or matrix.shape != (2, SAMPLES)):
                                raise RuntimeError(f"Decoder did not return owned complex64 IQ on receiver {self.index}")
                            capture = DecodedCapture(matrix, tuple(map(float, rssi_gain)), native_refill_ns,
                                                     refill_ns, timestamp, metadata_ns)
                            config = SnapshotConfig(self.config.rx_theta_in_pis, self.config.rx_spacing,
                                                    self.config.lo, self.config.rf_bandwidth,
                                                    tuple(self.config.gain_control_modes))
                            if snapshot_executor is not None:
                                generation.emit("handoff_publish", **self.native_identity,
                                                iq_array_id=id(matrix), complex64_bytes=matrix.nbytes, owned=True)
                                # An admitted pair contributes at most two tasks. Both capture
                                # calls join their tasks before the pair can release its reservation.
                                future = snapshot_executor.submit(
                                    prepare_traced, runner, capture, config, generation, self.native_identity,
                                )
                        except BaseException as error:
                            generation.emit("arm_abort", **self.native_identity, error=repr(error))
                            generation.abort()
                            # Decoder exception frames can retain the native buffer wrapper.
                            clear_frames(error.__traceback__)
                            raise
                        finally:
                            self._destroy_buffer(generation)
                        destroy_ns = NOW()
                        if generation.resume:
                            self.measure_queue("resume_after_destroy", generation=generation)
                finally:
                    if self.closing.is_set():
                        self.close()
            except BaseException as error:
                generation.abort()
                if future is not None and not future.cancel():
                    try:
                        future.result()
                    except BaseException as prep_error:
                        error.add_note(f"Snapshot preparation also failed: {prep_error!r}")
                raise

            if future is None:
                snapshot, timing = prepare_traced(runner, capture, config, generation, self.native_identity)
            else:
                snapshot, timing = future.result()
            return snapshot, dict(
                **generation.identity, start_ns=start_ns, native_refill_ns=capture.native_refill_ns,
                refill_ns=capture.refill_ns, capture_unix_s=capture.timestamp,
                metadata_done_ns=capture.metadata_ns, buffer_destroyed_ns=destroy_ns, **timing,
            )

    return Receiver


def load_armed_runner(path):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != ARMED_RUNNER_SHA256:
        raise RuntimeError(f"Frozen armed runner hash changed: {path}")
    spec = spec_from_file_location("frozen_armed_runner", path)
    armed = module_from_spec(spec)
    spec.loader.exec_module(armed)
    return armed


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--armed-runner", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--mode", choices=("capture", "pf"), required=True)
    parser.add_argument("--variant", choices=("control", "handoff"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--stall-start", type=int)
    parser.add_argument("--stall-ticks", type=int)
    parser.add_argument("--audit-ready-queue", action="store_true")
    options, runner_args = parser.parse_known_args(argv)
    if (options.stall_start is None) != (options.stall_ticks is None):
        parser.error("specify both --stall-start and --stall-ticks")
    options.stall_end = None
    if options.stall_start is not None:
        options.stall_end = options.stall_start + options.stall_ticks
        if options.stall_start < 4 or options.stall_ticks < 8 or options.stall_end + 2 > options.ticks:
            parser.error("stall requires at least 4 lead, 8 withheld and 2 recovery slots")
    if options.mode == "capture" and "--record" in runner_args:
        parser.error("recording requires PF mode")
    return options, runner_args


def main():
    options, runner_args = parse_options()
    armed = load_armed_runner(options.armed_runner.resolve())
    runner, prepare_decoder = armed.load_frozen_inputs(options.runner.resolve(), options.decoder.resolve())
    evidence = armed.Evidence()
    snapshot_workers = SNAPSHOT_WORKERS if options.variant == "handoff" else 0
    trial = dict(
        session_id=evidence.session_id, variant=options.variant, mode=options.mode,
        ticks=options.ticks, warmup=options.warmup,
        audit_ready_queue=options.audit_ready_queue,
        queue_budget_ns=armed.QUEUE_BUDGET_NS if options.audit_ready_queue else None,
        stall_start=options.stall_start, stall_ticks=options.stall_ticks, pid=os.getpid(),
        gate_condition="both_full_queued_blocks" if options.audit_ready_queue else "both_native_opens",
        transport="ordinary USB IIO", buffer_lifetime="fresh per admitted pair", decode="single-pass",
        hardware_sample_time_valid=False, frozen_probe_sha256=armed.FROZEN_PROBES,
        decoder_sha256=armed.DECODER_SHA256, armed_runner_sha256=ARMED_RUNNER_SHA256,
        snapshot_workers=snapshot_workers,
        snapshot_schedule="worker_after_publish" if snapshot_workers else "capture_thread_after_destroy",
    )
    write_original = runner.write_json

    def write_json(path, value):
        if path.name in {"live_admission.json", "summary.json"}:
            value = dict(value, arm_trial=trial)
        if path.name == "live_admission.json":
            value["capture_api"] = f"fresh ordinary IIO native open and single-pass decoder ({trial['gate_condition']})"
        if path.name == "radio_after.json":
            for entry in value:
                if not entry.get("error") and entry["final_local_scan_mask"] != entry["identity"]["initial_local_scan_mask"]:
                    entry["mismatches"]["local_scan_mask"] = [
                        entry["identity"]["initial_local_scan_mask"], entry["final_local_scan_mask"],
                    ]
        write_original(path, value)

    argv = [str(options.runner), "--out", str(options.out), "--ticks", str(options.ticks),
            "--warmup", str(options.warmup), *runner_args]
    if options.out.exists():
        raise FileExistsError(options.out)
    status = "error"
    evidence.emit("run_start", **trial)
    try:
        with ExitStack() as stack:
            snapshot_executor = None
            if snapshot_workers:
                snapshot_executor = stack.enter_context(ThreadPoolExecutor(
                    max_workers=snapshot_workers, thread_name_prefix="snapshot-prep",
                    initializer=runner.numba.set_num_threads, initargs=(2,),
                ))
            # The prior armed admission and read gates apply to both schedules.
            pair_options = argparse.Namespace(**vars(options))
            pair_options.variant = "armed"
            stack.enter_context(patch.object(runner, "Receiver", receiver_type(
                armed, runner, prepare_decoder, evidence, snapshot_executor,
            )))
            stack.enter_context(patch.object(runner, "Window", armed.window_type(runner, pair_options, evidence)))
            stack.enter_context(patch.object(runner, "write_json", write_json))
            if options.mode == "capture":
                stack.enter_context(patch.object(runner, "benchmark", armed.capture_only_benchmark(runner)))
            stack.enter_context(patch.object(sys, "argv", argv))
            runner.main()
        status = "ok"
    except BaseException as error:
        evidence.emit("run_error", error=repr(error))
        raise
    finally:
        evidence.emit("run_end", status=status, session_id=evidence.session_id)
        if options.out.is_dir():
            armed.write_rows(options.out / "lifecycle.jsonl", sorted(evidence.rows, key=lambda row: row["at_ns"]))


if __name__ == "__main__":
    main()
