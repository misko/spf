"""Paced ordinary-IIO capture on two radios, with isolated parity and USB trials."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import functools
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

import adi
import iio
import numpy as np
import yaml

from live import DEVICES, PPlus, Receiver, host_status

NOW = time.monotonic_ns
PERIOD_NS = 250_000_000
SAMPLES = 524288
PAYLOAD_BYTES = SAMPLES * 8
ARMS = ("fresh_pyadi", "persistent_direct", "fresh_direct", "persistent_pyadi")
SKIP_TICKS = [*range(2, 6), *range(10, 18), *range(22, 34)]


def raw_decoder_api():
    from decoder import prepare_standard_iio_decoder, warm_standard_iio_decoder
    warm_standard_iio_decoder()
    return prepare_standard_iio_decoder


def digest(array):
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def usb_path(uri):
    bus, device, _interface = (int(value) for value in uri.removeprefix("usb:").split("."))
    return f"/dev/bus/usb/{bus:03d}/{device:03d}"


class Source(Receiver):
    def __init__(self, sdr, uri, serial, firmware, raw, *, index, arm, prepare_decoder):
        super().__init__(sdr, uri, serial, firmware, raw)
        if self.config.buffer_size != SAMPLES:
            raise ValueError("Unexpected samples per channel")
        if sdr.rx_channel_names != [channel.id for channel in self.scan_channels]:
            raise ValueError("PyADI receive channel order differs from scan order")
        self.index = index
        self.arm = arm
        self.persistent = arm.startswith("persistent_")
        self.use_direct = arm.endswith("_direct")
        self.prepare_decoder = prepare_decoder
        self.decoder = None
        self.init_count = 0
        self.refill_count = 0
        self.destroy_count = 0
        self.initial_mask = self.identity["initial_local_scan_mask"]
        self.prior_parity = None

    def refill(self):
        self.refill_start_ns = NOW()
        count = iio._buffer_refill(self.sdr._rxbuf._buffer)
        self.refill_end_ns = NOW()
        self.refill_count += 1
        if count != PAYLOAD_BYTES:
            raise RuntimeError(f"Short refill on {self.identity['uri']}: {count}")
        return count

    def open_buffer(self):
        if self.sdr._rxbuf is None:
            self.sdr._rx_init_channels()
            self.init_count += 1
            # Preserve the installed PyADI receive code and measure its native call.
            self.sdr._rxbuf.refill = self.refill

    def close_buffer(self):
        if self.sdr._rxbuf is not None:
            self.decoder = None
            self.sdr.rx_destroy_buffer()
            self.destroy_count += 1
        for channel, enabled in zip(self.scan_channels, self.initial_mask, strict=True):
            channel.enabled = bool(enabled)

    def close(self):
        if self.sdr is not None:
            try:
                self.close_buffer()
            finally:
                super().close()

    def capture_tick(self, tick, audit, parity):
        start_ns = NOW()
        pre_init_count, pre_destroy_count = self.init_count, self.destroy_count
        parity_result = None
        try:
            self.open_buffer()
            init_done_ns = NOW()
            if self.use_direct:
                count = self.refill()
                if self.decoder is None:
                    self.decoder = self.prepare_decoder(self.sdr._rxbuf, self.scan_channels, SAMPLES)
                matrix = self.decoder.decode(self.sdr._rxbuf, count)
                rx_done_ns = decode_done_ns = NOW()
            else:
                iq = self.sdr.rx()
                rx_done_ns = NOW()
                # Match the existing SPF conversion. Its timestamp precedes packing.
            if parity:
                raw = self.sdr._rxbuf.read()
                refill_count = self.refill_count
                # Only the reference capture above refills. Both paths read these bytes.
                decoder = self.prepare_decoder(self.sdr._rxbuf, self.scan_channels, SAMPLES)
                direct = decoder.decode(self.sdr._rxbuf, len(raw))
                converted = np.vstack(iq).astype(np.complex64, copy=False)
                matching = np.array_equal(converted.view(np.uint32), direct.view(np.uint32))
                if not matching or self.refill_count != refill_count:
                    raise RuntimeError(f"Bit parity or no-extra-refill check failed on radio {self.index}")
                if raw != self.sdr._rxbuf.read():
                    raise RuntimeError("Native refill bytes changed during parity")
                if np.shares_memory(converted, direct):
                    raise RuntimeError("Parity outputs unexpectedly alias")
                if self.prior_parity is not None:
                    prior_matrix, prior_hash = self.prior_parity
                    if np.shares_memory(prior_matrix, direct) or digest(prior_matrix) != prior_hash:
                        raise RuntimeError("Subsequent refill altered an earlier owned matrix")
                direct_hash = digest(direct)
                parity_result = dict(
                    raw_sha256=digest(raw), reference_sha256=digest(converted),
                    direct_sha256=direct_hash, native_bytes=len(raw), bit_exact=matching,
                    prior_ownership_verified=self.prior_parity is not None,
                    compared_components=converted.size * 2, owned=direct.flags.owndata,
                    contiguous=direct.flags.c_contiguous, shape=list(direct.shape), dtype=str(direct.dtype),
                    scan_format=[
                        {name: getattr(channel.data_format, name) for name in
                         ("length", "bits", "shift", "is_signed", "is_fully_defined", "is_be", "with_scale", "repeat")}
                        for channel in self.scan_channels
                    ],
                )
                self.prior_parity = direct, direct_hash
            rssi_gain = PPlus.get_rssi_and_gain(self)
            metadata_done_ns = NOW()
        finally:
            if not self.persistent:
                self.close_buffer()
        destroy_done_ns = NOW()
        if not self.use_direct:
            matrix = np.vstack(iq).astype(np.complex64, copy=False)
            decode_done_ns = NOW()
        if (matrix.shape != (2, SAMPLES) or matrix.dtype != np.complex64
                or not matrix.flags.c_contiguous or not matrix.flags.owndata):
            raise RuntimeError(f"Invalid IQ ownership or layout on radio {self.index}")
        snapshot_ns = NOW()
        result = dict(
            event="capture", tick=tick, radio=self.index, start_ns=start_ns,
            init_done_ns=init_done_ns, refill_start_ns=self.refill_start_ns,
            refill_end_ns=self.refill_end_ns, rx_done_ns=rx_done_ns,
            decode_done_ns=decode_done_ns, metadata_done_ns=metadata_done_ns,
            destroy_done_ns=destroy_done_ns, snapshot_ns=snapshot_ns,
            complex64_bytes=matrix.nbytes, transport_iq_bytes=PAYLOAD_BYTES,
            buffer_created=self.init_count - pre_init_count,
            buffer_destroyed=self.destroy_count - pre_destroy_count,
        )
        if audit or parity:
            if not np.isfinite(rssi_gain).all() or any(
                np.ptp(lane) == 0 for lane in [matrix[0].real, matrix[0].imag, matrix[1].real, matrix[1].imag]
            ):
                raise RuntimeError(f"Invalid IQ or metadata values on radio {self.index}")
            result.update(iq_sha256=digest(matrix), rssis=list(rssi_gain[:2]), gains=list(rssi_gain[2:]))
        if parity_result is not None:
            result["parity"] = parity_result
        return result


def sleep_until(target):
    while (remaining := target - NOW()) > 0:
        time.sleep(remaining / 1e9)


def collect_pair(pending, tick, rows):
    captures = [future.result(timeout=12) for future in pending]
    rows.extend(captures)
    rows.append(dict(event="pair_ready", tick=tick, at_ns=max(row["snapshot_ns"] for row in captures)))


def measure_pending(receiver, phase, tick):
    attr = receiver.sdr._rxadc.buffer_attrs.get("data_available")
    record = dict(event="data_available", radio=receiver.index, phase=phase, tick=tick, start_ns=NOW())
    try:
        value = attr.value
        record.update(value=value, allocated_bytes=int(value))
    except Exception as error:
        record.update(error=repr(error), errno=getattr(error, "errno", None))
    record["end_ns"] = NOW()
    return record


def repeat_with_stall(receivers, rows, pool, repeats, parity):
    def probe(phase, tick):
        pending = [pool.submit(measure_pending, receiver, phase, tick) for receiver in receivers]
        rows.extend(future.result(timeout=8) for future in pending)

    for tick in range(repeats):
        probe("before_stall", tick)
        stall_start = NOW()
        rows.append(dict(event="stall_start", tick=tick, at_ns=stall_start))
        for label, delay in (("settled", 100_000_000), ("middle", 1_000_000_000), ("pre_resume", 2_000_000_000)):
            sleep_until(stall_start + delay)
            probe(label, tick)
        rows.append(dict(event="stall_resume", tick=tick, at_ns=NOW()))
        pending = [pool.submit(receiver.capture_tick, tick, True, parity) for receiver in receivers]
        collect_pair(pending, tick, rows)
        probe("post_refill", tick)


def run(out, arm, mode, ticks, bindings, config, prepare_decoder):
    rows = []
    audit = mode == "audit"
    parity = arm.endswith("_pyadi") and mode in {"parity", "freshness"}
    skip_ticks = set(SKIP_TICKS if audit else [])
    before_status = host_status()
    rows.append(dict(
        event="begin", at_ns=NOW(), arm=arm, mode=mode, serials=[serial for serial, _ in DEVICES],
        usbfs_paths=[usb_path(bindings[serial]) for serial, _ in DEVICES],
        period_ns=PERIOD_NS, buffer_samples=SAMPLES, raw_bytes_per_radio=PAYLOAD_BYTES,
        ticks=ticks, skip_ticks=sorted(skip_ticks), libiio_version=list(iio.version),
        niceness=os.getpriority(os.PRIO_PROCESS, 0), cpu_affinity=sorted(os.sched_getaffinity(0)),
        host_start=before_status,
    ))
    try:
        with ExitStack() as stack:
            receivers = []
            for idx, ((serial, firmware), raw) in enumerate(zip(DEVICES, config["receivers"], strict=True)):
                uri = bindings[serial]
                sdr = adi.ad9361(uri=uri)
                try:
                    receiver = Source(sdr, uri, serial, firmware, raw, index=idx,
                                      arm=arm, prepare_decoder=prepare_decoder)
                except BaseException:
                    PPlus._destroy_iio_sdr(sdr)
                    raise
                stack.callback(receiver.close)
                receivers.append(receiver)
            rows.append(dict(event="settings_before", at_ns=NOW(), receivers=[
                dict(identity=receiver.identity, state=receiver.before) for receiver in receivers
            ]))
            try:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    # Both buffers are opened and exercised before starting scoring.
                    if mode != "parity":
                        for tick in range(-3, 0):
                            pending = [pool.submit(receiver.capture_tick, tick, audit, parity)
                                       for receiver in receivers]
                            collect_pair(pending, tick, rows)
                    if mode == "freshness":
                        repeat_with_stall(receivers, rows, pool, ticks, parity)
                    else:
                        pace_capture(receivers, rows, pool, ticks, skip_ticks, audit, parity,
                                     queue_probe=mode == "cadence_queue")
            finally:
                for receiver in receivers:
                    start = NOW()
                    receiver.close_buffer()
                    rows.append(dict(event="cleanup", radio=receiver.index, start_ns=start,
                                     end_ns=NOW(), init_count=receiver.init_count,
                                     refill_count=receiver.refill_count, destroy_count=receiver.destroy_count))
                after = [receiver.readback() for receiver in receivers]
                rows.append(dict(event="settings_after", at_ns=NOW(), receivers=after))
                if any(row.get("error") or row["mismatches"]
                       or row["final_local_scan_mask"] != receiver.initial_mask
                       for row, receiver in zip(after, receivers, strict=True)):
                    raise RuntimeError("Radio state or scan mask did not survive round trip")
    except BaseException as error:
        rows.append(dict(event="error", at_ns=NOW(), detail=repr(error)))
        raise
    finally:
        rows.append(dict(event="end", at_ns=NOW(), host_end=host_status()))
        with out.open("x") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")


def pace_capture(receivers, rows, pool, ticks, skip_ticks, audit, parity, queue_probe):
    def probe(phase, tick):
        pending = [pool.submit(measure_pending, receiver, phase, tick) for receiver in receivers]
        rows.extend(future.result(timeout=8) for future in pending)

    epoch = NOW() + 150_000_000
    rows.append(dict(event="epoch", at_ns=epoch))
    sleep_until(epoch)
    usage_begin = resource.getrusage(resource.RUSAGE_SELF)
    pending, pending_tick = [], None
    for tick in range(ticks):
        due = epoch + tick * PERIOD_NS
        deadline = due + PERIOD_NS
        sleep_until(due)
        if pending and all(future.done() for future in pending):
            collect_pair(pending, pending_tick, rows)
            pending = []
        decision = NOW()
        if tick in skip_ticks:
            status = "deliberate_skip"
        elif decision >= deadline:
            status = "expired"
        elif pending:
            status = "busy"
        else:
            status = "admitted"
            pending_tick = tick
            if queue_probe:
                probe("before_capture", tick)
            pending = [pool.submit(receiver.capture_tick, tick, audit, parity) for receiver in receivers]
            if queue_probe:
                collect_pair(pending, tick, rows)
                pending = []
                probe("after_capture", tick)
        rows.append(dict(event="opportunity", tick=tick, due_ns=due, deadline_ns=deadline,
                         status=status, at_ns=decision))
    scored_end = epoch + ticks * PERIOD_NS
    sleep_until(scored_end)
    rows.append(dict(event="scored_end", at_ns=scored_end))
    if pending:
        collect_pair(pending, pending_tick, rows)
    usage_end = resource.getrusage(resource.RUSAGE_SELF)
    rows.append(dict(event="usage", at_ns=NOW(), user_seconds=usage_end.ru_utime - usage_begin.ru_utime,
                     system_seconds=usage_end.ru_stime - usage_begin.ru_stime, peak_rss_kib=usage_end.ru_maxrss))


def interrupted(_signum, _frame):
    raise KeyboardInterrupt("watchdog signaled capture")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--mode", choices=("timing", "audit", "parity", "freshness", "cadence_queue"), required=True)
    parser.add_argument("--ticks", type=int, required=True)
    parser.add_argument("--blocks", type=int, default=5)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bindings", required=True, type=Path)
    parser.add_argument("--capture-config", required=True, type=Path)
    args = parser.parse_args()
    if args.ticks < 1 or args.blocks < 1 or os.getpriority(os.PRIO_PROCESS, 0) != 19:
        parser.error("run at nice +19 with positive ticks and blocks")
    if args.arm is None and args.mode != "timing":
        parser.error("each diagnostic mode requires an explicit arm")
    if args.mode == "parity" and not args.arm.endswith("_pyadi"):
        parser.error("parity uses PyADI reference capture before decoding its bytes")
    if args.mode == "audit" and args.ticks <= max(SKIP_TICKS) + 1:
        parser.error("audit needs at least one post-stall opportunity")
    signal.signal(signal.SIGTERM, interrupted)
    bindings = json.loads(args.bindings.read_text())
    config = yaml.safe_load(args.capture_config.read_text())
    prepare = raw_decoder_api() if args.arm is None or args.arm.endswith("_direct") or args.mode in {"parity", "freshness"} else None
    trial = functools.partial(run, mode=args.mode, ticks=args.ticks, bindings=bindings,
                              config=config, prepare_decoder=prepare)
    if args.arm:
        trial(args.out, args.arm)
    else:
        for block in range(args.blocks):
            order = ARMS[block % len(ARMS):] + ARMS[:block % len(ARMS)]
            if block % 2:
                order = order[::-1]
            for arm in order:
                print(f"block={block + 1:02d} mode={arm}", flush=True)
                trial(args.out / f"trial_{block + 1:02d}_{arm}.jsonl", arm)


if __name__ == "__main__":
    main()
