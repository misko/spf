"""Compare independent and pair-gated fresh ordinary-IIO capture."""

import argparse
from concurrent.futures import CancelledError, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import fields
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from threading import Barrier, get_native_id
import time
from traceback import clear_frames
from unittest.mock import patch
from uuid import uuid4


NOW = time.monotonic_ns
SAMPLES = 524_288
PAYLOAD_BYTES = SAMPLES * 8
OPEN_TIMEOUT_S = 4.0
QUEUE_BUDGET_NS = 200_000_000
FROZEN_PROBES = {
    "live.py": "0b462d731496dd51f78c3bede85560e74007a1f0965cec033f18347dfba58195",
    "admission.py": "71dc13682320eaf954e3b949469139a0cbf9ef996009d19116e26effd120451c",
    "queue_adapter.py": "06bf421faec95a896ff16fc240a579fe5da48c7b871b9ecffcddbac657042f83",
}
DECODER_SHA256 = "f57d44a7d542c750b35bad7043bf0f9c09e52bded6c80b8659acc4e0fafdc7a3"


def check_hash(path, expected):
    with path.open("rb") as stream:
        digest = file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise RuntimeError(f"Frozen benchmark input hash changed: {path}")


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_frozen_inputs(runner_path, decoder_path):
    if runner_path.name != "live.py":
        raise ValueError("--runner must point to the frozen paired admission live.py")
    for name, expected in FROZEN_PROBES.items():
        check_hash(runner_path.parent / name, expected)
    check_hash(decoder_path, DECODER_SHA256)
    sys.path.insert(0, str(runner_path.parent))
    runner = load_module("frozen_paired_admission_live", runner_path)
    for name in ("admission", "queue_adapter"):
        if Path(sys.modules[name].__file__).resolve() != runner_path.parent / f"{name}.py":
            raise RuntimeError(f"Resolved {name} outside the frozen probe directory")
    decoder = load_module("frozen_standard_iio_decoder", decoder_path)
    decoder.warm_standard_iio_decoder()
    return runner, decoder.prepare_standard_iio_decoder


def write_rows(path, rows):
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


class Evidence:
    def __init__(self):
        self.session_id = uuid4().hex
        self.rows = []

    def emit(self, event, *, at_ns=None, epoch=None, tick=None, capture_id=None,
             receiver=None, serial=None, generation=None, **details):
        self.rows.append(dict(event=event, at_ns=NOW() if at_ns is None else at_ns,
                              epoch=epoch, tick=tick, capture_id=capture_id, receiver=receiver,
                              serial=serial, generation=generation, native_tid=get_native_id(),
                              **details))


class PairGeneration:
    """Own the two one-use gates and their deadlines for a single admission."""

    def __init__(self, evidence, capture_id, epoch, tick, variant, audit_ready_queue, resume):
        self.evidence = evidence
        self.identity = dict(capture_id=capture_id, epoch=epoch, tick=tick,
                             generation=f"{evidence.session_id}:{capture_id}")
        self.resume = resume
        self.queue_deadline_ns = None
        self.open_gate = None
        self.queue_gate = None
        if variant == "armed":
            self.open_gate = Barrier(2, action=self._opened, timeout=OPEN_TIMEOUT_S)
            if audit_ready_queue:
                self.queue_gate = Barrier(2, action=self._release)

    def emit(self, event, **details):
        self.evidence.emit(event, **self.identity, **details)

    def _opened(self):
        if self.queue_gate is None:
            self._release()
            return
        at_ns = NOW()
        self.queue_deadline_ns = at_ns + QUEUE_BUDGET_NS
        self.emit("arm_pair_ready", at_ns=at_ns, queue_deadline_ns=self.queue_deadline_ns)

    def _release(self):
        condition = "both_native_opens" if self.queue_gate is None else "both_full_queued_blocks"
        self.emit("gate_release", gate_condition=condition)

    def wait_to_read(self, receiver):
        if self.open_gate is None:
            return
        self.open_gate.wait()
        if self.queue_gate is None:
            return
        while NOW() < self.queue_deadline_ns:
            nbytes = receiver.measure_queue("armed", generation=self)
            remaining_ns = self.queue_deadline_ns - NOW()
            if remaining_ns <= 0:
                break
            if nbytes >= PAYLOAD_BYTES:
                self.queue_gate.wait(timeout=remaining_ns / 1e9)
                return
            time.sleep(min(2_000_000, remaining_ns) / 1e9)
        raise TimeoutError("Both radios did not report a complete DMA block inside the queue deadline")

    def abort(self):
        if self.open_gate is not None:
            self.open_gate.abort()
        if self.queue_gate is not None:
            self.queue_gate.abort()


def receiver_type(runner, prepare_decoder, evidence):
    np = runner.np

    class Receiver(runner.Receiver):
        def __init__(self, sdr, uri, serial, firmware, raw):
            super().__init__(sdr, uri, serial, firmware, raw)
            self.index = next(index for index, (expected, _) in enumerate(runner.DEVICES) if expected == serial)
            self.native_identity = dict(receiver=self.index, serial=serial)
            self.initial_scan_mask = self.identity["initial_local_scan_mask"]
            self.opened = self.refilled = self.destroyed = 0
            if sdr.rx_channel_names != [channel.id for channel in self.scan_channels]:
                raise RuntimeError("PyADI receive channel order differs from IIO scan order")
            if sdr._rx_unbuffered_data or not sdr._complex_data or sdr._rx_annotated:
                raise RuntimeError("Expected ordinary buffered complex IQ")

        @contextmanager
        def stage(self, generation, name):
            generation.emit(f"{name}_begin", **self.native_identity)
            result = {}
            try:
                yield result
            except BaseException as error:
                generation.emit(f"{name}_end", **self.native_identity, **result, status="error", error=repr(error))
                raise
            else:
                generation.emit(f"{name}_end", **self.native_identity, **result, status="ok")

        def measure_queue(self, phase, *, generation=None, epoch=None, tick=None):
            emit = generation.emit if generation is not None else evidence.emit
            coordinates = {} if generation is not None else dict(epoch=epoch, tick=tick)
            start_ns = NOW()
            try:
                count = int(self.sdr._rxadc.buffer_attrs["data_available"].value)
                if count < 0:
                    raise ValueError(f"Unexpected negative device queue count {count}")
            except BaseException as error:
                end_ns = NOW()
                emit("data_available", at_ns=end_ns, start_ns=start_ns, end_ns=end_ns,
                     phase=phase, status="error", error=repr(error), **self.native_identity, **coordinates)
                raise
            end_ns = NOW()
            emit("data_available", at_ns=end_ns, start_ns=start_ns, end_ns=end_ns,
                 phase=phase, status="ok", allocated_bytes=count, **self.native_identity, **coordinates)
            return count

        def _destroy_buffer(self, generation):
            if not self.sdr._rxbuf:
                return
            with self.stage(generation, "destroy"):
                self.sdr.rx_destroy_buffer()
                if self.sdr._rxbuf:
                    raise RuntimeError("Receive buffer survived destruction")
            self.destroyed += 1

        def _decode(self, count):
            decoder = prepare_decoder(self.sdr._rxbuf, self.scan_channels, SAMPLES)
            return decoder.decode(self.sdr._rxbuf, count)

        def _native_capture(self, generation):
            if self.sdr._rxbuf:
                raise RuntimeError("A receive buffer survived into a new generation")
            if generation.resume:
                self.measure_queue("resume_before_arm", generation=generation)
            with self.stage(generation, "arm"):
                self.sdr._rx_init_channels()
                if not self.sdr._rxbuf:
                    raise RuntimeError("Native open returned without a buffer")
            self.opened += 1
            generation.wait_to_read(self)
            with self.stage(generation, "read") as read:
                count = runner.iio._buffer_refill(self.sdr._rxbuf._buffer)
                read_end_ns = NOW()
                read["at_ns"] = read_end_ns
                read["bytes_returned"] = count
                if count != PAYLOAD_BYTES:
                    raise RuntimeError(f"Receiver {self.index} returned {count} bytes instead of {PAYLOAD_BYTES}")
            self.refilled += 1
            with self.stage(generation, "decode"):
                matrix = self._decode(count)
            refill_ns = NOW()
            timestamp = time.time()
            with self.stage(generation, "metadata"):
                rssi_gain = runner.PPlus.get_rssi_and_gain(self)
            return matrix, rssi_gain, read_end_ns, refill_ns, timestamp, NOW()

        def capture(self, generation):
            start_ns = NOW()
            try:
                with self.capture_lock:
                    if self.closing.is_set():
                        generation.abort()
                        raise CancelledError()
                    try:
                        capture = self._native_capture(generation)
                    except BaseException as error:
                        generation.emit("arm_abort", **self.native_identity, error=repr(error))
                        generation.abort()
                        # Decoder traceback frames may own the Python buffer wrapper.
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
            matrix, rssi_gain, native_refill_ns, refill_ns, timestamp, metadata_ns = capture
            # Match the frozen collector's snapshot normalization and validations.
            buffer = runner._legacy_rx_buffer(matrix, rssi_gain[:2], rssi_gain[2:])
            if buffer.signal_matrix.shape != (2, SAMPLES) or buffer.signal_matrix.dtype != np.complex64:
                raise RuntimeError(f"Unexpected IQ shape or dtype on receiver {self.index}")
            if not np.isfinite(buffer.signal_matrix).all() or not np.isfinite(rssi_gain).all():
                raise RuntimeError("Nonfinite IQ, RSSI or gain")
            for channel in buffer.signal_matrix:
                if np.ptp(channel.real) == 0 or np.ptp(channel.imag) == 0:
                    raise RuntimeError(f"Constant IQ component on receiver {self.index}")
            prepared_ns = NOW()
            snapshot = runner.DataSnapshotV7(
                **{field.name: getattr(buffer, field.name) for field in fields(runner.DataSnapshotV7)
                   if hasattr(buffer, field.name) and field.name != "requested_gain_modes"},
                system_timestamp=timestamp,
                rx_theta_in_pis=self.config.rx_theta_in_pis,
                rx_spacing=self.config.rx_spacing,
                rx_lo=self.config.lo,
                rx_bandwidth=self.config.rf_bandwidth,
                avg_phase_diff=runner.get_avg_phase_fast2(buffer.signal_matrix),
                requested_gain_modes=tuple(self.config.gain_control_modes),
            )
            snapshot_ns = NOW()
            iq_sha256 = runner.digest(snapshot.signal_matrix)
            generation.emit("snapshot_ready", **self.native_identity, iq_sha256=iq_sha256,
                            complex64_bytes=snapshot.signal_matrix.nbytes, snapshot_ns=snapshot_ns)
            return snapshot, dict(
                **generation.identity, start_ns=start_ns, native_refill_ns=native_refill_ns,
                refill_ns=refill_ns, capture_unix_s=timestamp, metadata_done_ns=metadata_ns,
                buffer_destroyed_ns=destroy_ns, prepared_ns=prepared_ns, snapshot_ns=snapshot_ns,
                iq_sha256=iq_sha256, complex64_bytes=snapshot.signal_matrix.nbytes,
                transport_iq_bytes=PAYLOAD_BYTES, rssis=snapshot.rssis.tolist(), gains=snapshot.gains.tolist(),
                hardware_sample_time_valid=snapshot.sample_time_valid,
            )

        def readback(self):
            with self.capture_lock:
                if self.sdr._rxbuf:
                    raise RuntimeError("Post-run readback found an open receive buffer")
                for channel, enabled in zip(self.scan_channels, self.initial_scan_mask, strict=True):
                    if channel.enabled != bool(enabled):
                        channel.enabled = bool(enabled)
            return super().readback()

        def close(self):
            self.closing.set()
            if self.capture_lock.acquire(blocking=False):
                try:
                    if self.sdr is not None:
                        sdr, self.sdr = self.sdr, None
                        try:
                            if sdr._rxbuf:
                                sdr.rx_destroy_buffer()
                                self.destroyed += 1
                            for channel, enabled in zip(self.scan_channels, self.initial_scan_mask, strict=True):
                                if channel.enabled != bool(enabled):
                                    channel.enabled = bool(enabled)
                        finally:
                            runner.PPlus._destroy_iio_sdr(sdr)
                            evidence.emit("receiver_cleanup", **self.native_identity, opens=self.opened,
                                          refills=self.refilled, destroys=self.destroyed)
                finally:
                    self.capture_lock.release()

    return Receiver


def window_type(runner, options, evidence):
    pair_type = sys.modules["admission"].Pair

    class Window(runner.Window):
        def __init__(self, name, receivers, executor, **limits):
            super().__init__(name, receivers, executor, **limits)
            self.stall = options.stall_start is not None and name == "measured"
            self.resume_generation = None

        def _event(self, event, pair=None, **details):
            if event == "opportunity" and pair is not None:
                resumed = self.stall and pair.tick >= options.stall_end and self.resume_generation is None
                pair.arm_generation = PairGeneration(
                    evidence, pair.capture_id, self.name, pair.tick, options.variant,
                    options.audit_ready_queue, resumed,
                )
                if resumed:
                    self.resume_generation = pair.arm_generation
            super()._event(event, pair, **details)

        def _radio(self, pair, ridx):
            receiver = self.receivers[ridx]
            with self.condition:
                if self.stop.is_set():
                    pair.arm_generation.abort()
                    raise CancelledError()
                if self.pending is not pair:
                    pair.arm_generation.abort()
                    raise RuntimeError("Receiver call without a pending pair reservation")
                pair.state = "capturing"
                self._event("capture_call", pair, receiver=ridx, serial=receiver.identity["serial"])
            return receiver.capture(pair.arm_generation)

        def _fail(self, error):
            if self.pending is not None:
                self.pending.arm_generation.abort()
            super()._fail(error)

        def _run_opportunities(self):
            if not self.stall:
                return super()._run_opportunities()
            self._run_stall_opportunities()

        def _run_stall_opportunities(self):
            # Keep the frozen admission window and add explicit withheld slots.
            probe_ticks = {
                options.stall_start + 1: "stall_entry",
                options.stall_start + options.stall_ticks // 2: "stall_midpoint",
                options.stall_end - 2: "stall_pre_resume",
            }
            for tick in range(self.ticks):
                due = self.start_ns + tick * self.period_ns
                expires = due + self.period_ns
                if self.stop.wait(max(0, (due - self.now()) / 1e9)):
                    return
                with self.condition:
                    decision = self.now()
                    self._check_deadlines(decision)
                    prior_state = self._state()
                    pair = None
                    if options.stall_start <= tick < options.stall_end:
                        outcome = "deliberate_skip"
                    elif decision >= expires:
                        outcome = "expired"
                    elif self.pending is not None:
                        outcome = "busy"
                    else:
                        outcome = "admitted"
                        pair = pair_type(f"{self.name}:{tick}", tick, due, decision)
                        self.pending = pair
                        self.admitted += 1
                    self.opportunities.append(dict(
                        epoch=self.name, tick=tick, due_ns=due, expires_ns=expires,
                        decision_ns=decision, outcome=outcome,
                        capture_id=pair.capture_id if pair else None, **prior_state,
                    ))
                    self._event("opportunity", pair, at_ns=decision, tick=tick, outcome=outcome)
                    if tick in (options.stall_start, options.stall_end):
                        event = "stall_start" if tick == options.stall_start else "stall_resume"
                        evidence.emit(event, at_ns=decision, epoch=self.name, tick=tick, due_ns=due)
                    if pair is not None:
                        for ridx in range(2):
                            future = self.executor.submit(self._radio, pair, ridx)
                            self.jobs.add(future)
                            future.add_done_callback(
                                lambda done, ridx=ridx, pair=pair: self._radio_done(pair, ridx, done)
                            )
                if tick in probe_ticks:
                    phase = probe_ticks[tick]
                    probes = [self.executor.submit(self._quiet_queue_probe, receiver, phase, tick)
                              for receiver in self.receivers]
                    for probe in probes:
                        probe.result(timeout=4)
            if self.stop.wait(max(0, (self.end_ns - self.now()) / 1e9)):
                return
            with self.condition:
                self.closed = True
                self.clock_closed_ns = self.now()
                self._event("window_closed", at_ns=self.clock_closed_ns, window_end_ns=self.end_ns)
                self.condition.notify_all()

        def _quiet_queue_probe(self, receiver, phase, tick):
            with receiver.capture_lock:
                if not self.stop.is_set():
                    receiver.measure_queue(phase, epoch=self.name, tick=tick)

        def summary(self):
            return dict(super().summary(), deliberate_skip=sum(
                row["outcome"] == "deliberate_skip" for row in self.opportunities
            ))

    return Window


def capture_only_benchmark(runner):
    def benchmark(args, _config, _dataset, _wrapper, receivers):
        limits = [("measured", {"ticks": args.ticks})]
        if args.warmup:
            limits.insert(0, ("warmup", {"target_admissions": args.warmup}))
        windows, captures = [], []
        seen = [set(), set()]
        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="capture",
                                    initializer=runner.numba.set_num_threads, initargs=(2,)) as executor:
                for phase, limit in limits:
                    window = runner.Window(phase, receivers, executor, **limit)
                    windows.append(window)
                    window.start()
                    try:
                        while (pair := window.claim(len(captures))) is not None:
                            radios = [pair.results[index][1] for index in range(2)]
                            captures.append(dict(
                                epoch=phase, warmup=phase == "warmup", frame=pair.frame, tick=pair.tick,
                                capture_id=pair.capture_id, due_ns=pair.due_ns, dispatch_ns=pair.dispatch_ns,
                                capture_ready_ns=pair.capture_ready_ns, claim_ns=pair.claim_ns, radios=radios,
                            ))
                            window.complete(pair)
                            pair.results.clear()
                    except BaseException as error:
                        window.close(error)
                        raise
                    else:
                        window.close()
        finally:
            for filename, attribute in (("opportunities.jsonl", "opportunities"),
                                        ("admission_events.jsonl", "events")):
                write_rows(args.out / filename, (entry for window in windows for entry in getattr(window, attribute)))
            write_rows(args.out / "capture_pairs.jsonl", captures)
            runner.write_json(args.out / "windows.json", [window.summary() for window in windows])

        for window in windows:
            for entry in window.events:
                if entry["event"] != "capture_return":
                    continue
                receiver = entry["receiver"]
                digest = entry["iq_sha256"]
                if digest in seen[receiver]:
                    raise RuntimeError(f"Repeated IQ digest for receiver {receiver}")
                seen[receiver].add(digest)
        for row in captures:
            if row["radios"][0]["iq_sha256"] == row["radios"][1]["iq_sha256"]:
                raise RuntimeError("Identical IQ across distinct receivers")
        measured = windows[-1].summary()
        scored = [row for row in captures if not row["warmup"]]
        if (measured["opportunity_count"] != args.ticks
                or measured["admitted"] != len(scored) + measured["expired_ready"]
                or len(captures) - len(scored) != args.warmup):
            raise RuntimeError("Capture-only window did not finish its accepted pairs and scheduled opportunities")
        ready = [event["at_ns"] for event in windows[-1].events if event["event"] == "pair_ready"]
        return dict(
            measured_window=measured, counts=dict(warmup=args.warmup, completed=len(scored), error=0),
            forwards=0, opportunity_hz=1e9 / runner.PERIOD_NS, samples_per_channel=SAMPLES,
            measured_window_seconds=args.ticks * runner.PERIOD_NS / 1e9,
            hardware_sample_timing_valid=False, hardware_sample_drops=None,
            timing=dict(
                acquisition_ms=runner.percentiles([
                    (row["capture_ready_ns"] - row["dispatch_ns"]) / 1e6 for row in scored
                ]),
                schedule_to_capture_ready_ms=runner.percentiles([
                    (row["capture_ready_ns"] - row["due_ns"]) / 1e6 for row in scored
                ]),
                capture_completion_gap_ms=runner.percentiles([(b - a) / 1e6 for a, b in zip(ready, ready[1:])]),
            ),
        )

    return benchmark


def parse_options():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--mode", choices=("capture", "pf"), required=True)
    parser.add_argument("--variant", choices=("control", "armed"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--stall-start", type=int)
    parser.add_argument("--stall-ticks", type=int)
    parser.add_argument("--audit-ready-queue", action="store_true")
    options, runner_args = parser.parse_known_args()
    if (options.stall_start is None) != (options.stall_ticks is None):
        parser.error("specify both --stall-start and --stall-ticks")
    options.stall_end = None
    if options.stall_start is not None:
        options.stall_end = options.stall_start + options.stall_ticks
        if options.stall_start < 4 or options.stall_ticks < 8 or options.stall_end + 2 > options.ticks:
            parser.error("stall requires at least 4 lead, 8 withheld and 2 recovery slots")
    if options.audit_ready_queue and options.variant != "armed":
        parser.error("ready-queue audit requires the armed variant")
    if options.mode == "capture" and "--record" in runner_args:
        parser.error("recording requires PF mode")
    return options, runner_args


def main():
    options, runner_args = parse_options()
    runner, prepare_decoder = load_frozen_inputs(options.runner.resolve(), options.decoder.resolve())
    evidence = Evidence()
    trial = dict(
        session_id=evidence.session_id, variant=options.variant, mode=options.mode,
        ticks=options.ticks, warmup=options.warmup,
        audit_ready_queue=options.audit_ready_queue, queue_budget_ns=QUEUE_BUDGET_NS if options.audit_ready_queue else None,
        stall_start=options.stall_start, stall_ticks=options.stall_ticks, pid=os.getpid(),
        gate_condition=("both_full_queued_blocks" if options.audit_ready_queue else "both_native_opens")
        if options.variant == "armed" else "independent_native_open",
        transport="ordinary USB IIO", buffer_lifetime="fresh per admitted pair", decode="single-pass",
        hardware_sample_time_valid=False, frozen_probe_sha256=FROZEN_PROBES, decoder_sha256=DECODER_SHA256,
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
        with (patch.object(runner, "Receiver", receiver_type(runner, prepare_decoder, evidence)),
              patch.object(runner, "Window", window_type(runner, options, evidence)),
              patch.object(runner, "write_json", write_json),
              patch.object(runner, "benchmark", runner.benchmark if options.mode == "pf" else capture_only_benchmark(runner)),
              patch.object(sys, "argv", argv)):
            runner.main()
        status = "ok"
    except BaseException as error:
        evidence.emit("run_error", error=repr(error))
        raise
    finally:
        evidence.emit("run_end", status=status, session_id=evidence.session_id)
        if options.out.is_dir():
            write_rows(options.out / "lifecycle.jsonl", sorted(evidence.rows, key=lambda row: row["at_ns"]))


if __name__ == "__main__":
    main()
