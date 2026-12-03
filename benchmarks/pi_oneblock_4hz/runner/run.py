"""Run paired 4 Hz admission through one persistent ordinary IIO block per radio."""

import argparse
from collections import deque
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from contextlib import ExitStack
from functools import partial
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import sys
from threading import Barrier, Lock, get_native_id
from time import monotonic_ns, time
from traceback import clear_frames
from unittest.mock import patch
from uuid import uuid4


HANDOFF_RUNNER_SHA256 = "1254314353c2d98cb2421ac49d3aaa40365d9f87a8c613346f3f24ed3507eea3"
SAMPLES = 524_288
PAYLOAD_BYTES = SAMPLES * 8
PAIR_CAPACITY = 2
GATE_TIMEOUT_S = 4
NOW = monotonic_ns


class Evidence:
    def __init__(self):
        self.session_id = uuid4().hex
        self.lock = Lock()
        self.initial_rows = []
        self.stream = None

    def start(self, out):
        with self.lock:
            if self.stream is None:
                self.stream = (out / "lifecycle.jsonl").open("x", buffering=262_144)
                self.stream.writelines(self.initial_rows)
                self.initial_rows.clear()

    def close(self):
        with self.lock:
            if self.stream is not None:
                self.stream.close()

    def emit(self, event, *, at_ns=None, epoch=None, tick=None, capture_id=None,
             receiver=None, serial=None, generation=None, **details):
        row = dict(event=event, at_ns=NOW() if at_ns is None else at_ns,
                   epoch=epoch, tick=tick, capture_id=capture_id, receiver=receiver,
                   serial=serial, generation=generation, native_tid=get_native_id(), **details)
        line = json.dumps(row, allow_nan=False) + "\n"
        with self.lock:
            if self.stream is None:
                self.initial_rows.append(line)
            else:
                self.stream.write(line)


class ReadGate:
    def __init__(self, evidence, epoch, tick, capture_id):
        self.evidence = evidence
        self.identity = dict(epoch=epoch, tick=tick, capture_id=capture_id,
                             generation=f"{evidence.session_id}:{capture_id}")
        self.barrier = Barrier(2, action=self.release, timeout=GATE_TIMEOUT_S)

    def release(self):
        self.emit("gate_release", gate_condition="both_native_workers_ready")

    def emit(self, event, **details):
        self.evidence.emit(event, **self.identity, **details)

    def abort(self):
        self.barrier.abort()


def receiver_type(armed, handoff, runner, prepare_decoder, options, evidence):
    parent = armed.receiver_type(runner, prepare_decoder, evidence)
    np = runner.np

    class Receiver(parent):
        def __init__(self, sdr, uri, serial, firmware, raw):
            super().__init__(sdr, uri, serial, firmware, raw)
            self.snapshot_config = handoff.SnapshotConfig(
                self.config.rx_theta_in_pis, self.config.rx_spacing, self.config.lo,
                self.config.rf_bandwidth, tuple(self.config.gain_control_modes),
            )
            self.decoder = None
            self.count_touched = False
            self.primed = False
            if not options.describe:
                self.raw["rx-buffers"] = 1

        def _set_buffer_count(self, gate, stage, count):
            with self.stage(gate, stage) as result:
                result["count"] = count
                result["return_code"] = self.sdr._rxadc.set_kernel_buffers_count(count)
                if result["return_code"] != 0:
                    raise RuntimeError(f"Receiver {self.index} did not acknowledge kernel buffer count {count}")

        def require_empty_queue(self, phase, **coordinates):
            count = self.measure_queue(phase, **coordinates)
            if count != 0:
                raise RuntimeError(f"Receiver {self.index} reports {count} bytes in {phase}, expected zero")

        def _refill(self, gate):
            gate.barrier.wait()
            with self.stage(gate, "read") as read:
                count = runner.iio._buffer_refill(self.sdr._rxbuf._buffer)
                ended_ns = NOW()
                read["at_ns"] = ended_ns
                read["bytes_returned"] = count
                if count != PAYLOAD_BYTES:
                    raise RuntimeError(f"Receiver {self.index} returned {count} bytes, expected {PAYLOAD_BYTES}")
            self.refilled += 1
            return count, ended_ns

        def prime(self, gate):
            try:
                with self.capture_lock:
                    if self.sdr._rxbuf or self.count_touched:
                        raise RuntimeError(f"Receiver {self.index} was already opened")
                    self.count_touched = True
                    self._set_buffer_count(gate, "configure_kernel_buffers", 1)
                    with self.stage(gate, "arm"):
                        self.sdr._rx_init_channels()
                        if not self.sdr._rxbuf:
                            raise RuntimeError("Native open returned without a buffer")
                    self.opened += 1
                    self._refill(gate)
                    self.decoder = prepare_decoder(self.sdr._rxbuf, self.scan_channels, SAMPLES)
                    self.require_empty_queue("after_prime", generation=gate)
                    self.primed = True
                    gate.emit("priming_discarded", **self.native_identity, transport_iq_bytes=PAYLOAD_BYTES)
            except BaseException as error:
                gate.abort()
                clear_frames(error.__traceback__)
                raise

        def capture(self, gate):
            start_ns = NOW()
            try:
                with self.capture_lock:
                    if self.closing.is_set():
                        raise CancelledError()
                    if not self.primed or not self.sdr._rxbuf:
                        raise RuntimeError(f"Receiver {self.index} has no primed native buffer")
                    count, native_refill_ns = self._refill(gate)
                    if options.audit_queues:
                        self.require_empty_queue("after_read", generation=gate)
                    with self.stage(gate, "decode"):
                        matrix = self.decoder.decode(self.sdr._rxbuf, count)
                        if (type(matrix) is not np.ndarray or not matrix.flags.owndata
                                or not matrix.flags.c_contiguous or matrix.base is not None
                                or matrix.dtype != np.complex64 or matrix.shape != (2, SAMPLES)):
                            raise RuntimeError(f"Decoder returned unowned or invalid IQ on receiver {self.index}")
                        matrix.setflags(write=False)
                    refill_ns = NOW()
                    timestamp = time()
                    with self.stage(gate, "metadata"):
                        rssi_gain = tuple(map(float, runner.PPlus.get_rssi_and_gain(self)))
                    metadata_ns = NOW()
                    capture = handoff.DecodedCapture(matrix, rssi_gain, native_refill_ns,
                                                     refill_ns, timestamp, metadata_ns)
                    owned_ns = NOW()
                    gate.emit("handoff_publish", at_ns=owned_ns, **self.native_identity,
                              iq_array_id=id(matrix), complex64_bytes=matrix.nbytes, owned=True, writeable=False)
                    return capture, start_ns, owned_ns
            except BaseException as error:
                gate.emit("arm_abort", **self.native_identity, error=repr(error))
                gate.abort()
                clear_frames(error.__traceback__)
                raise

        def _release_native(self):
            teardown = ReadGate(evidence, "cleanup", None, "cleanup")
            self.decoder = None
            self._destroy_buffer(teardown)
            if self.count_touched:
                self._set_buffer_count(teardown, "restore_kernel_buffers", options.restore_kernel_buffers)
                self.count_touched = False
            for channel, enabled in zip(self.scan_channels, self.initial_scan_mask, strict=True):
                if channel.enabled != bool(enabled):
                    channel.enabled = bool(enabled)

        def readback(self):
            with self.capture_lock:
                try:
                    self._release_native()
                except Exception as error:
                    return dict(identity=self.identity, error=repr(error))
            return super().readback()

        def close(self):
            self.closing.set()
            with self.capture_lock:
                if self.sdr is None:
                    return
                try:
                    self._release_native()
                finally:
                    sdr, self.sdr = self.sdr, None
                    runner.PPlus._destroy_iio_sdr(sdr)
                    evidence.emit("receiver_cleanup", **self.native_identity, opens=self.opened,
                                  refills=self.refilled, destroys=self.destroyed)

    return Receiver


def validate_capture(runner, capture, ridx):
    matrix, rssi_gain = capture.matrix, capture.rssi_gain
    if not runner.np.isfinite(matrix).all() or len(rssi_gain) != 4 or not runner.np.isfinite(rssi_gain).all():
        raise RuntimeError(f"Nonfinite IQ, RSSI or gain on receiver {ridx}")
    for channel in matrix:
        if runner.np.ptp(channel.real) == 0 or runner.np.ptp(channel.imag) == 0:
            raise RuntimeError(f"Constant IQ component on receiver {ridx}")
    return None, dict(iq_sha256=runner.digest(matrix), complex64_bytes=matrix.nbytes,
                      transport_iq_bytes=PAYLOAD_BYTES, rssis=list(rssi_gain[:2]),
                      gains=list(rssi_gain[2:]), hardware_sample_time_valid=False)


def prepare_result(runner, snapshot_callback, receiver, gate, acquisition):
    capture, start_ns, owned_ns = acquisition
    if snapshot_callback is None:
        snapshot, timing = validate_capture(runner, capture, receiver.index)
    else:
        identity = dict(receiver.native_identity, iq_array_id=id(capture.matrix))
        gate.emit("snapshot_prepare_begin", **identity)
        try:
            snapshot, timing = snapshot_callback(runner, capture, receiver.snapshot_config, receiver.index)
        except BaseException as error:
            gate.emit("snapshot_prepare_end", **identity, status="error", error=repr(error))
            raise
        gate.emit("snapshot_prepare_end", **identity, status="ok")
        gate.emit("snapshot_ready", **identity, iq_sha256=timing["iq_sha256"],
                  complex64_bytes=timing["complex64_bytes"], snapshot_ns=timing["snapshot_ns"])
    return snapshot, dict(**gate.identity, start_ns=start_ns, owned_ns=owned_ns,
                          native_refill_ns=capture.native_refill_ns, refill_ns=capture.refill_ns,
                          capture_unix_s=capture.timestamp, metadata_done_ns=capture.metadata_ns,
                          buffer_destroyed_ns=None, **timing)


def window_type(runner, options, evidence, snapshot_executor, prepare):
    pair_type = sys.modules["admission"].Pair
    capture_timeout = runner.CAPTURE_TIMEOUT_NS
    drain_timeout = runner.DRAIN_TIMEOUT_NS

    class Window(runner.Window):
        pf_pair = None

        def __init__(self, name, receivers, executor, **limits):
            super().__init__(name, receivers, executor, **limits)
            self.downstream = deque()
            self.stall_markers = {}
            self.withheld = set()
            self.probe_ticks = {}
            if name == "measured":
                for start, end in options.stalls:
                    self.stall_markers.update({start: "stall_start", end: "stall_resume"})
                    self.withheld.update(range(start, end))
                    self.probe_ticks.update({start + 1: "stall_entry",
                                             (start + end) // 2: "stall_midpoint",
                                             end - 2: "stall_pre_resume"})

        def _state(self):
            pair = self.downstream[0] if self.downstream else None
            return dict(super()._state(), downstream_count=len(self.downstream),
                        downstream_head_id=pair.capture_id if pair else None,
                        downstream_head_state=pair.state if pair else None)

        def _fail(self, error):
            if self.pending is not None:
                self.pending.gate.abort()
            super()._fail(error)

        def _radio(self, pair, ridx):
            receiver = self.receivers[ridx]
            with self.condition:
                if self.stop.is_set():
                    raise CancelledError()
                if self.pending is not pair:
                    raise RuntimeError("Receiver call without an acquisition reservation")
                pair.state = "capturing"
                self._event("capture_call", pair, receiver=ridx, serial=receiver.identity["serial"])
            return receiver.capture(pair.gate)

        def _acquired(self, pair, ridx, future):
            with self.condition:
                self.jobs.discard(future)
                if self.stop.is_set():
                    return
                try:
                    pair.owned[ridx] = future.result()
                    if len(pair.owned) != 2:
                        return
                    if self.pending is not pair:
                        raise RuntimeError("Owned pair lacks acquisition reservation")
                    pair.state = "preparing"
                    self.pending = None
                    release_ns = self.now()
                    self._event("acquisition_release", pair, at_ns=release_ns)
                    pair.gate.emit("acquisition_release", at_ns=release_ns)
                    self.condition.notify_all()
                    for index, receiver in enumerate(self.receivers):
                        work = snapshot_executor.submit(prepare, receiver, pair.gate, pair.owned.pop(index))
                        self.jobs.add(work)
                        work.add_done_callback(partial(self._radio_done, pair, index))
                except BaseException as error:
                    self._event("capture_error", pair, receiver=ridx, error=repr(error))
                    self._fail(error)

        def _run_opportunities(self):
            tick = 0
            while self.ticks is None or tick < self.ticks:
                due = self.start_ns + tick * self.period_ns
                expires = due + self.period_ns
                if self.stop.wait(max(0, (due - self.now()) / 1e9)):
                    return
                with self.condition:
                    if self.stop.is_set():
                        return
                    decision = self.now()
                    self._check_deadlines(decision)
                    prior_state = self._state()
                    pair = None
                    if tick in self.withheld:
                        outcome = "deliberate_skip"
                    elif decision >= expires:
                        outcome = "expired"
                    elif self.pending is not None:
                        outcome = "busy"
                    elif len(self.downstream) + int(self.processing is not None) >= PAIR_CAPACITY:
                        outcome = "downstream_full"
                    else:
                        outcome = "admitted"
                        pair = pair_type(f"{self.name}:{tick}", tick, due, decision)
                        pair.gate = ReadGate(evidence, self.name, tick, pair.capture_id)
                        pair.owned = {}
                        self.pending = pair
                        self.downstream.append(pair)
                        self.admitted += 1
                    self.opportunities.append(dict(
                        epoch=self.name, tick=tick, due_ns=due, expires_ns=expires,
                        decision_ns=decision, outcome=outcome,
                        capture_id=pair.capture_id if pair else None, **prior_state,
                    ))
                    self._event("opportunity", pair, at_ns=decision, tick=tick, outcome=outcome)
                    if tick in self.stall_markers:
                        evidence.emit(self.stall_markers[tick], at_ns=decision,
                                      epoch=self.name, tick=tick, due_ns=due)
                    if pair is not None:
                        # Schedule both threads before callbacks can complete the pair.
                        jobs = [self.executor.submit(self._radio, pair, index) for index in range(2)]
                        self.jobs.update(jobs)
                        for index, job in enumerate(jobs):
                            job.add_done_callback(partial(self._acquired, pair, index))
                    if self.admitted == self.target_admissions:
                        self.end_ns = self.now()
                        break
                if options.audit_queues and tick in self.probe_ticks:
                    probes = [self.executor.submit(self._probe, receiver, self.probe_ticks[tick], tick)
                              for receiver in self.receivers]
                    for probe in probes:
                        probe.result(timeout=GATE_TIMEOUT_S)
                tick += 1
            if self.stop.wait(max(0, (self.end_ns - self.now()) / 1e9)):
                return
            with self.condition:
                self.closed = True
                self.clock_closed_ns = self.now()
                self._event("window_closed", at_ns=self.clock_closed_ns, window_end_ns=self.end_ns)
                self.condition.notify_all()

        def _probe(self, receiver, phase, tick):
            with receiver.capture_lock:
                if not self.stop.is_set():
                    receiver.require_empty_queue(phase, epoch=self.name, tick=tick)

        def _check_deadlines(self, at_ns):
            super()._check_deadlines(at_ns)
            if self.downstream:
                pair = self.downstream[0]
                if pair.state != "ready" and at_ns >= pair.dispatch_ns + capture_timeout:
                    raise TimeoutError(f"Pair did not reach snapshot readiness: {pair.capture_id}")

        def claim(self, frame):
            with self.condition:
                if self.processing is not None:
                    raise RuntimeError("The previous pair still owns the processing stage")
                try:
                    while True:
                        now = self.now()
                        self._check_deadlines(now)
                        pair = self.downstream[0] if self.downstream else None
                        if pair is not None and pair.state == "ready":
                            self.downstream.popleft()
                            ready_wait_ns = now - pair.capture_ready_ns
                            if self.ticks is not None and ready_wait_ns >= self.period_ns:
                                self.expired_ready += 1
                                self._event("ready_expired", pair, at_ns=now,
                                            capture_ready_ns=pair.capture_ready_ns,
                                            ready_wait_ns=ready_wait_ns)
                                pair.results.clear()
                                continue
                            self.processing = pair
                            pair.claim_ns = now
                            pair.frame = frame
                            pair.pf_updated = False
                            if options.mode == "pf":
                                Window.pf_pair = pair
                            self.claimed += 1
                            self._event("claim", pair, at_ns=now, frame=frame)
                            return pair
                        if self.closed and pair is None:
                            self.drained_ns = self.now()
                            self._event("drained", at_ns=self.drained_ns)
                            return None
                        deadlines = []
                        if pair is not None:
                            deadlines.append(pair.dispatch_ns + capture_timeout)
                        if self.end_ns is not None:
                            deadlines.append(self.end_ns + drain_timeout)
                        timeout = max(0, (min(deadlines) - now) / 1e9) if deadlines else None
                        self.condition.wait(timeout)
                except BaseException as error:
                    self._fail(error)
                    raise

        def complete(self, pair):
            with self.condition:
                if options.mode == "pf":
                    if Window.pf_pair is not pair or not pair.pf_updated:
                        raise RuntimeError("Completed pair did not produce its PF update")
                    Window.pf_pair = None
                super().complete(pair)
                pair.results.clear()

        def close(self, error=None):
            try:
                super().close(error)
            finally:
                with self.condition:
                    self.pending = None
                    self.downstream.clear()
                    self.processing = None
                    Window.pf_pair = None

        def summary(self):
            return dict(super().summary(), downstream_capacity=PAIR_CAPACITY,
                        downstream_full=sum(row["outcome"] == "downstream_full" for row in self.opportunities),
                        deliberate_skip=sum(row["outcome"] == "deliberate_skip" for row in self.opportunities))

    return Window


def prime_receivers(receivers, evidence):
    gate = ReadGate(evidence, "prime", None, "prime")
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="prime") as executor:
        jobs = [executor.submit(receiver.prime, gate) for receiver in receivers]
        try:
            wait(jobs)
            for job in jobs:
                job.result()
        finally:
            gate.abort()


def load_handoff_runner(path):
    with path.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != HANDOFF_RUNNER_SHA256:
        raise RuntimeError(f"Frozen handoff runner hash changed: {path}")
    spec = spec_from_file_location("frozen_handoff_runner", path)
    handoff = module_from_spec(spec)
    spec.loader.exec_module(handoff)
    return handoff


def parse_options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--handoff-runner", type=Path, required=True)
    parser.add_argument("--armed-runner", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--decoder", type=Path, required=True)
    parser.add_argument("--mode", choices=("capture", "pf"), required=True)
    parser.add_argument("--variant", choices=("oneblock",), default="oneblock")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ticks", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--stall-start", type=int)
    parser.add_argument("--stalls")
    parser.add_argument("--stall-ticks", type=int)
    parser.add_argument("--audit-queues", "--audit-ready-queue", action="store_true")
    parser.add_argument("--restore-kernel-buffers", type=int, default=4)
    parser.add_argument("--snapshot-mode", choices=("frozen", "owned", "inference"), default="frozen")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--describe", action="store_true")
    options, runner_args = parser.parse_known_args(argv)
    if options.ticks <= 0 or options.warmup < 0 or options.restore_kernel_buffers < 1:
        parser.error("ticks and restore count must be positive, and warmup must be nonnegative")
    if options.record and (options.mode == "capture" or options.snapshot_mode == "inference"):
        parser.error("recording requires PF mode and preservation of all snapshot fields")
    if options.stall_start is not None and options.stalls is not None:
        parser.error("specify either --stall-start or --stalls")
    starts = []
    if options.stalls is not None:
        try:
            starts = [int(value) for value in options.stalls.split(",")]
        except ValueError:
            parser.error("--stalls requires a comma-separated list of start ticks")
    elif options.stall_start is not None:
        starts = [options.stall_start]
    elif options.stall_ticks is not None:
        parser.error("--stall-ticks requires --stall-start or --stalls")
    length = options.stall_ticks if options.stall_ticks is not None else 8
    options.stalls = [(start, start + length) for start in starts]
    previous_end = 2
    for start, end in options.stalls:
        if length < 8 or start < previous_end + 2 or end + 2 > options.ticks:
            parser.error("stalls require four lead ticks, eight withheld ticks, and two recovery ticks")
        previous_end = end
    if options.record:
        runner_args.append("--record")
    if options.describe:
        runner_args.append("--describe")
    return options, runner_args


def main():
    options, runner_args = parse_options()
    if options.out.exists():
        raise FileExistsError(options.out)
    handoff = load_handoff_runner(options.handoff_runner.resolve())
    armed = handoff.load_armed_runner(options.armed_runner.resolve())
    runner, prepare_decoder = armed.load_frozen_inputs(options.runner.resolve(), options.decoder.resolve())
    snapshot_callback = None
    if options.mode == "pf":
        snapshot_callback = handoff.prepare_snapshot
        if options.snapshot_mode != "frozen":
            snapshot = armed.load_module("oneblock_snapshot", Path(__file__).resolve().parents[1] / "cpu" / "snapshot.py")
            snapshot_callback = partial(snapshot.prepare_snapshot, mode=options.snapshot_mode, record=options.record)
    evidence = Evidence()
    trial = dict(
        session_id=evidence.session_id, variant=options.variant, mode=options.mode, ticks=options.ticks,
        warmup=options.warmup, audit_queues=options.audit_queues, stall_start=options.stall_start,
        stall_ticks=options.stalls[0][1] - options.stalls[0][0] if options.stalls else None,
        stalls=options.stalls, pid=os.getpid(), gate_condition="both_native_workers_ready",
        transport="ordinary USB IIO", buffer_lifetime="persistent per receiver", decode="single-pass",
        requested_kernel_buffers=1, restored_kernel_buffers=options.restore_kernel_buffers,
        discarded_priming_pairs=1, acquisition_capacity=1, downstream_capacity=PAIR_CAPACITY,
        hardware_sample_time_valid=False, frozen_probe_sha256=armed.FROZEN_PROBES,
        decoder_sha256=armed.DECODER_SHA256, armed_runner_sha256=handoff.ARMED_RUNNER_SHA256,
        handoff_runner_sha256=HANDOFF_RUNNER_SHA256, snapshot_mode=options.snapshot_mode,
    )
    write_original = runner.write_json
    frozen_benchmark = runner.benchmark if options.mode == "pf" else armed.capture_only_benchmark(runner)

    def write_json(path, value):
        if path.name == "radio_before.json":
            evidence.start(options.out)
        if path.name in {"live_admission.json", "summary.json"}:
            value = dict(value, oneblock_trial=trial)
        if path.name == "live_admission.json":
            value["capture_api"] = "persistent one-block ordinary USB IIO with paired admission"
        if path.name == "radio_after.json":
            for entry in value:
                if not entry.get("error") and entry["final_local_scan_mask"] != entry["identity"]["initial_local_scan_mask"]:
                    entry["mismatches"]["local_scan_mask"] = [
                        entry["identity"]["initial_local_scan_mask"], entry["final_local_scan_mask"],
                    ]
        write_original(path, value)

    def benchmark(args, config, dataset, wrapper, receivers):
        prime_receivers(receivers, evidence)
        config["collector"]["kernel-buffer-count-programmed"] = True
        (args.out / "live_capture.yaml").write_text(runner.yaml.safe_dump(config))
        result = frozen_benchmark(args, config, dataset, wrapper, receivers)
        result.update(acquisition_capacity=1, downstream_capacity=PAIR_CAPACITY)
        return result

    argv = [str(options.runner), "--out", str(options.out), "--ticks", str(options.ticks),
            "--warmup", str(options.warmup), *runner_args]
    status = "error"
    evidence.emit("run_start", **trial)
    try:
        with ExitStack() as stack:
            snapshot_executor = stack.enter_context(ThreadPoolExecutor(
                max_workers=2, thread_name_prefix="snapshot-prep",
                initializer=runner.numba.set_num_threads, initargs=(2,),
            ))
            prepare = partial(prepare_result, runner, snapshot_callback)
            Window = window_type(runner, options, evidence, snapshot_executor, prepare)
            stack.enter_context(patch.object(runner, "Receiver", receiver_type(
                armed, handoff, runner, prepare_decoder, options, evidence,
            )))
            stack.enter_context(patch.object(runner, "Window", Window))
            if options.mode == "pf":
                original_update = runner.PFSingleThetaDualRadioNN.update

                def update(pf, observation):
                    pair = Window.pf_pair
                    if pair is None or pair.pf_updated:
                        raise RuntimeError("PF update lacks a unique processing claim")
                    result = original_update(pf, observation)
                    pair.pf_updated = True
                    pair.gate.emit("pf_update", frame=pair.frame)
                    return result

                stack.enter_context(patch.object(runner.PFSingleThetaDualRadioNN, "update", update))
            stack.enter_context(patch.object(runner, "write_json", write_json))
            stack.enter_context(patch.object(runner, "benchmark", benchmark))
            stack.enter_context(patch.object(sys, "argv", argv))
            runner.main()
        status = "ok"
    except BaseException as error:
        evidence.emit("run_error", error=repr(error))
        raise
    finally:
        evidence.emit("run_end", status=status, session_id=evidence.session_id)
        if options.out.is_dir():
            evidence.start(options.out)
        evidence.close()


if __name__ == "__main__":
    main()
