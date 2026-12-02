"""Benchmark paired Pluto+ capture, the live FP32 wrapper, and causal PF."""

import argparse
from concurrent.futures import CancelledError, FIRST_EXCEPTION, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import fields
from functools import partial
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
from threading import Event, Lock, local
import time
from types import SimpleNamespace
from unittest.mock import patch

import adi
import numba
import numpy as np
import torch
import yaml

import spf
from spf.data_collector import DataSnapshotV7, DroneDataCollectorRawV7
from spf.dataset.spf_dataset import training_only_keys, v5inferencedataset
from spf.dataset.spf_nn_dataset_wrapper import v5spfdataset_nn_wrapper
from spf.filters import filters
from spf.filters.particle_dual_radio_nn_filter import PFSingleThetaDualRadioNN
from spf.rf import get_avg_phase_fast2
from spf.scripts.zarr_utils import zarr_open_from_lmdb_store_cm
from spf.sdrpluto.sdr_controller import PPlus, _legacy_rx_buffer, rx_config_from_receiver_yaml

NOW = time.monotonic_ns
PARTICLES = 32768
CAPTURE_TIMEOUT_S = 8.0
DATASET_TIMEOUT_S = 30.0
PAIR_POLL_SECONDS = 0.002
DEVICES = (
    ("usb:1.6.5", "1040007c4a94000211000b009186843ef2"),
    ("ip:192.168.1.20", "1040005e0b100007100010000bf33a5d4d"),
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(value):
    return sha256(memoryview(np.ascontiguousarray(value)).cast("B")).hexdigest()


def host_status():
    return {
        "temperature_c": int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000,
        "throttled": subprocess.check_output(["vcgencmd", "get_throttled"], timeout=3, text=True).strip(),
        "load_average": os.getloadavg(),
    }


class Receiver:
    def __init__(self, sdr, uri, serial, raw):
        self.sdr = sdr
        self.capture_lock = Lock()
        self.closing = Event()
        context = sdr._ctx
        context.set_timeout(3000)
        if context.attrs.get("hw_serial") != serial:
            raise RuntimeError(f"{uri} hardware serial differs from expected {serial}")
        self.identity = dict(uri=uri, serial=serial, firmware=context.attrs["fw_version"])
        self.phy = self.sdr._ctrl
        first, second = [self.phy.find_channel(f"voltage{channel}") for channel in range(2)]
        lo = self.phy.find_channel("altvoltage0", is_output=True)
        self.attributes = {
            "fir": self.phy.find_channel("out").attrs["voltage_filter_fir_en"],
            "sample_rate": first.attrs["sampling_frequency"],
            "bandwidth": first.attrs["rf_bandwidth"],
            "lo": lo.attrs["frequency"],
            "rx_powerdown": lo.attrs["powerdown"],
            "phase_inversion_debug_attr": self.phy.debug_attrs["adi,rx1-rx2-phase-inversion-enable"],
            "mode0": first.attrs["gain_control_mode"],
            "mode1": second.attrs["gain_control_mode"],
            "gain0": first.attrs["hardwaregain"],
            "gain1": second.attrs["hardwaregain"],
        }
        self.before = self.settings()
        if any(float(value.split()[0]) > -80 for value in self.before["tx"]["gains"]):
            raise RuntimeError(f"{uri} TX gain is above the muted level")
        if any(value != "0" for value in self.before["tx"]["dds_raw"]):
            raise RuntimeError(f"{uri} TX DDS is enabled")
        if self.before["rx_powerdown"] != "0":
            raise RuntimeError(f"{uri} RX is powered down")
        self.raw = dict(
            raw,
            **{
                "receiver-uri": f"pluto://{uri}",
                "rx-transport": "iio",
                "rx-gains": [float(self.before[f"gain{ch}"].split()[0]) for ch in range(2)],
                "rx-gain-modes": [self.before[f"mode{ch}"] for ch in range(2)],
                "filter_fir_en": int(self.before["fir"]),
                "f-sampling": int(self.before["sample_rate"]),
                "f-carrier": int(self.before["lo"]),
                "bandwidth": int(self.before["bandwidth"]),
            },
        )
        for key in ("direct-usb", "rx-gain", "rx-gain-mode"):
            self.raw.pop(key, None)
        self.config = rx_config_from_receiver_yaml(self.raw)
        self.sdr.rx_enabled_channels = [0, 1]
        self.sdr.rx_buffer_size = self.config.buffer_size

    def settings(self):
        context = self.sdr._ctx
        tx_lo = self.phy.find_channel("altvoltage1", is_output=True)
        dds = context.find_device("cf-ad9361-dds-core-lpc")
        return {
            **{name: attr.value for name, attr in self.attributes.items()},
            "fir_table": self.phy.attrs["filter_fir_config"].value,
            "rx_path_rates": self.phy.attrs["rx_path_rates"].value,
            "tx": {
                "lo": tx_lo.attrs["frequency"].value,
                "powerdown": tx_lo.attrs["powerdown"].value,
                "gains": [
                    self.phy.find_channel(f"voltage{channel}", is_output=True).attrs["hardwaregain"].value
                    for channel in range(2)
                ],
                "dds_raw": [channel.attrs["raw"].value for channel in dds.channels if "raw" in channel.attrs],
            },
        }

    def readback(self):
        if not self.capture_lock.acquire(blocking=False):
            return dict(identity=self.identity, error="Capture is still active")
        try:
            after = self.settings()
        except Exception as error:
            return dict(identity=self.identity, error=repr(error))
        finally:
            self.capture_lock.release()
        changing_agc = {
            f"gain{channel}" for channel in range(2) if self.before[f"mode{channel}"] != "manual"
        }
        mismatches = {
            name: [value, after[name]]
            for name, value in self.before.items()
            if name not in changing_agc and after[name] != value
        }
        return dict(identity=self.identity, state=after, mismatches=mismatches)

    def close(self):
        self.closing.set()
        if self.capture_lock.acquire(blocking=False):
            try:
                if self.sdr is not None:
                    sdr, self.sdr = self.sdr, None
                    PPlus._destroy_iio_sdr(sdr)
            finally:
                self.capture_lock.release()

    def capture(self):
        start_ns = NOW()
        try:
            with self.capture_lock:
                if self.closing.is_set():
                    raise CancelledError()
                try:
                    iq = self.sdr.rx()
                    refill_ns = NOW()
                    timestamp = time.time()
                    rssi_gain = PPlus.get_rssi_and_gain(self)
                    metadata_done_ns = NOW()
                finally:
                    # Refresh the capture buffer for each slot.
                    self.sdr.rx_destroy_buffer()
        finally:
            if self.closing.is_set():
                self.close()
        buffer_destroyed_ns = NOW()
        buffer = _legacy_rx_buffer(iq, rssi_gain[:2], rssi_gain[2:])
        if (buffer.signal_matrix.shape != (2, self.config.buffer_size)
                or buffer.signal_matrix.dtype != np.complex64):
            raise RuntimeError(f"Unexpected IQ shape or dtype on {self.identity['uri']}")
        if not np.isfinite(buffer.signal_matrix).all() or not np.isfinite(rssi_gain).all():
            raise RuntimeError("Nonfinite IQ, RSSI or gain")
        prepared_ns = NOW()
        snapshot = DataSnapshotV7(
            **{field.name: getattr(buffer, field.name) for field in fields(DataSnapshotV7)
               if hasattr(buffer, field.name) and field.name != "requested_gain_modes"},
            system_timestamp=timestamp,
            rx_theta_in_pis=self.config.rx_theta_in_pis,
            rx_spacing=self.config.rx_spacing,
            rx_lo=self.config.lo,
            rx_bandwidth=self.config.rf_bandwidth,
            avg_phase_diff=get_avg_phase_fast2(buffer.signal_matrix),
            requested_gain_modes=tuple(self.config.gain_control_modes),
        )
        snapshot_ns = NOW()
        return snapshot, dict(
            start_ns=start_ns, refill_ns=refill_ns, capture_unix_s=timestamp,
            metadata_done_ns=metadata_done_ns, buffer_destroyed_ns=buffer_destroyed_ns,
            prepared_ns=prepared_ns, snapshot_ns=snapshot_ns,
            iq_sha256=digest(snapshot.signal_matrix), complex64_bytes=snapshot.signal_matrix.nbytes,
            transport_iq_bytes=snapshot.signal_matrix.size * 4,
            rssis=snapshot.rssis.tolist(), gains=snapshot.gains.tolist(),
            hardware_sample_time_valid=snapshot.sample_time_valid,
        )


def benchmark(args, config, dataset, wrapper, receivers, *, pose_for_snapshot=None):
    if len(receivers) != 2:
        raise ValueError("Expected two receivers")
    if not (args.pairs > 0 and args.warmup >= 0 and 0 < args.hz <= 100):
        raise ValueError("Invalid pair count, warmup count, or cadence")
    prefetch = bool(getattr(args, "prefetch", False))
    overlap_archive = bool(getattr(args, "overlap_archive", False))
    audit_features = getattr(args, "audit_features", False)
    forwards, rows = [], []
    seen, last_refill = [set(), set()], [None, None]
    heading = dict(heading=0.0, gps=(0.0, 0.0), gps_time=0.0)
    writer_state = local()
    collector = DroneDataCollectorRawV7.__new__(DroneDataCollectorRawV7)
    collector.position_controller = SimpleNamespace(
        get_position_bearing_and_time=lambda: getattr(writer_state, "pose", heading)
    )

    def publish_rendered(index, ridx, data):
        dataset.write_to_idx(index, ridx, data)
        writer_state.published.set_result(NOW())

    collector.realtime_v5inf = SimpleNamespace(write_to_idx=publish_rendered)
    collector.data_filename = None
    collector.yaml_config = config
    period = round(1e9 / args.hz)
    steps = args.warmup + args.pairs
    estimate_angular = filters.estimate_angular_dim0
    stop_capture = Event()
    epoch_ns = None
    pending = None
    radio_jobs = []
    row = None

    def capture_pair(due_ns):
        remaining = max(0, due_ns - NOW()) / 1e9
        if stop_capture.wait(remaining):
            raise CancelledError()
        dispatch = NOW()
        radio_jobs[:] = [capture_executor.submit(receiver.capture) for receiver in receivers]
        done, _ = wait(radio_jobs, timeout=CAPTURE_TIMEOUT_S, return_when=FIRST_EXCEPTION)
        for future in radio_jobs:
            if future in done:
                future.result()
        if len(done) != len(receivers):
            raise TimeoutError("Timed out waiting for the paired capture")
        snapshots, radios = zip(*(future.result() for future in radio_jobs))
        return dispatch, NOW(), snapshots, radios

    def write_snapshot(ridx, index, snapshot, published):
        writer_state.published = published
        if pose_for_snapshot is not None:
            writer_state.pose = pose_for_snapshot(snapshot)
        collector.write_to_record_matrix(ridx, index, snapshot)
        return NOW()

    def resolve_unpublished(publication, writer):
        if publication.done():
            return
        error = CancelledError() if writer.cancelled() else writer.exception()
        if error is None:
            error = RuntimeError("Writer completed without publishing features")
        publication.set_exception(error)

    def await_rendered_pair(index, published, writers):
        ready, _ = wait(published, return_when=FIRST_EXCEPTION)
        for publication in ready:
            publication.result()
        row["render_publish_ns_by_radio"] = [publication.result() for publication in published]
        # Wait for the reader to store both items, and check writer failures.
        deadline = time.monotonic() + DATASET_TIMEOUT_S
        checks = 0
        while True:
            for writer in writers:
                if writer.done():
                    writer.result()
            with dataset.lock:
                entry = dataset.store.get(index)
                checks += 1
                if (entry is not None and entry["count"] == len(receivers)
                        and all(value is not None for value in entry["data"])):
                    row["pair_ready_ns"] = NOW()
                    row["pair_ready_checks"] = checks
                    return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"The dataset did not receive both features for frame {index}")
            time.sleep(PAIR_POLL_SECONDS)

    def join_writers(writers):
        row["stage"] = "archive_join"
        row["archive_join_start_ns"] = NOW()
        archive_done = [writer.result() for writer in writers]
        row.update(
            archive_done_ns_by_radio=archive_done, archive_done_ns=max(archive_done),
            render_done_ns=max(archive_done),
            archive_join_wait_ns=NOW() - row["archive_join_start_ns"],
        )

    def get_pair(index):
        nonlocal epoch_ns, pending, row
        warmup = index < args.warmup
        slot = index if warmup else index - args.warmup
        if slot == 0:
            epoch_ns = NOW()
        due = epoch_ns + slot * period
        row = dict(frame=index, slot=slot, warmup=warmup, due_ns=due, stage="capture")
        if pending is None:
            pending = coordinator.submit(capture_pair, due)
        wait_start = NOW()
        dispatch, ready, snapshots, radios = pending.result()
        pending = None
        row.update(
            dispatch_ns=dispatch, capture_ready_ns=ready, acquisition_ns=ready - dispatch,
            capture_wait_ns=NOW() - wait_start,
        )
        radios = [dict(radio) for radio in radios]
        row["radios"] = radios
        for ridx, radio in enumerate(radios):
            iq_hash = radio["iq_sha256"]
            if iq_hash in seen[ridx]:
                raise RuntimeError(f"Repeated IQ digest for receiver {ridx}")
            seen[ridx].add(iq_hash)
            refill = radio["refill_ns"]
            radio["refill_gap_ns"] = None if last_refill[ridx] is None else refill - last_refill[ridx]
            last_refill[ridx] = refill
        if radios[0]["iq_sha256"] == radios[1]["iq_sha256"]:
            raise RuntimeError("Identical IQ across distinct receivers")
        if prefetch and index + 1 < steps and index + 1 != args.warmup:
            pending = coordinator.submit(capture_pair, due + period)
        row["stage"] = "render_record"
        row["render_start_ns"] = NOW()
        published = [Future() for _ in receivers]
        writers = [
            writer_executors[ridx].submit(write_snapshot, ridx, index, snapshot, published[ridx])
            for ridx, snapshot in enumerate(snapshots)
        ]
        for publication, writer in zip(published, writers):
            writer.add_done_callback(partial(resolve_unpublished, publication))
        await_rendered_pair(index, published, writers)
        if not overlap_archive:
            join_writers(writers)
        row.update(stage="wrapper", wrapper_start_ns=NOW())
        old_count = len(forwards)
        try:
            annotated = wrapper.get_inference_for_idx(index)
            if len(forwards) != old_count + 1:
                raise RuntimeError("Expected one forward per new pair")
        except BaseException as error:
            if overlap_archive:
                for ridx, writer in enumerate(writers):
                    writer_error = writer.exception()
                    if writer_error is not None:
                        error.add_note(f"Receiver {ridx} writer also failed: {writer_error!r}")
            raise
        row["wrapper_done_ns"] = NOW()
        if overlap_archive:
            join_writers(writers)
        row["nn_archive_overlap_ns"] = max(
            0, min(row["forward_done_ns"], row["archive_done_ns"]) - row["nn_start_ns"],
        )
        row["stage"] = "checks"
        for head in ("single", "paired"):
            likelihoods = torch.stack([value[head].reshape(-1) for value in annotated])
            if (likelihoods.shape != (2, 65) or likelihoods.dtype != torch.float32
                    or not likelihoods.isfinite().all() or (likelihoods < 0).any()):
                raise RuntimeError(f"Invalid {head} likelihood")
            torch.testing.assert_close(likelihoods.sum(dim=1), torch.ones(2), rtol=1e-5, atol=1e-6)
            row[f"{head}_likelihoods"] = likelihoods.tolist()
        if audit_features:
            row["north_likelihood_sha256"] = digest(likelihoods.detach().numpy())
        row["checks_done_ns"] = NOW()
        row["stage"] = "pf"
        return annotated

    def start_forward(_model, _inputs):
        row["nn_start_ns"] = NOW()

    def count_forward(_model, inputs, output):
        forwards.append(NOW())
        row["forward_done_ns"] = forwards[-1]
        if audit_features:
            row["model_input_sha256"] = {
                name: digest(value.detach().numpy()) for name, value in inputs[0].items()
            }
            row["model_output_sha256"] = {
                name: digest(output[name].detach().numpy()) for name in ("single", "paired")
            }

    def finish_estimate(particles, weights):
        mean, variance = estimate_angular(particles, weights)
        finished = NOW()
        if not mean.isfinite().all() or not variance.isfinite().all():
            raise RuntimeError("Nonfinite PF estimate")
        radios = row["radios"]
        row.pop("stage")
        row.update(
            status="ok", finish_ns=finished, elapsed_ns=finished - row["dispatch_ns"],
            capture_ready_to_render_ns=row["render_start_ns"] - row["capture_ready_ns"],
            render_record_ns=row["render_done_ns"] - row["render_start_ns"],
            render_to_pair_ready_ns=row["pair_ready_ns"] - row["render_start_ns"],
            render_to_bearing_ns=finished - row["render_start_ns"],
            dispatch_to_archive_done_ns=row["archive_done_ns"] - row["dispatch_ns"],
            wrapper_ns=row["wrapper_done_ns"] - row["wrapper_start_ns"],
            pf_update_estimate_ns=finished - row["checks_done_ns"],
            schedule_to_bearing_ns=finished - row["due_ns"], mean=mean.tolist(), variance=variance.tolist(),
            refill_skew_ns=abs(radios[0]["refill_ns"] - radios[1]["refill_ns"]),
            oldest_host_refill_to_bearing_ns=finished - min(radio["refill_ns"] for radio in radios),
        )
        log.write(json.dumps(row, allow_nan=False) + "\n")
        rows.append(row)
        if len(rows) == 1 or len(rows) % 8 == 0:
            print(f"{len(rows)} forwards, {host_status()}", flush=True)
        return mean, variance

    with ExitStack() as stack:
        pre_hook = wrapper.model.register_forward_pre_hook(start_forward)
        stack.callback(pre_hook.remove)
        hook = wrapper.model.register_forward_hook(count_forward)
        stack.callback(hook.remove)
        log = stack.enter_context((args.out / "frames.jsonl").open("x", buffering=1))
        stack.enter_context(patch.object(filters, "estimate_angular_dim0", new=finish_estimate))
        if args.record:
            collector.data_filename = str(args.out / "iq.zarr")
            collector.setup_record_matrix()
            stack.callback(collector.zarr.store.close)
        writer_executors = [
            stack.enter_context(ThreadPoolExecutor(
                max_workers=1, thread_name_prefix=f"writer-r{ridx}",
                initializer=numba.set_num_threads, initargs=(2,),
            ))
            for ridx in range(len(receivers))
        ]
        capture_executor = ThreadPoolExecutor(
            max_workers=2, thread_name_prefix="capture", initializer=numba.set_num_threads, initargs=(2,)
        )
        coordinator = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pair")
        observations = SimpleNamespace(absolute=True, get_inference_for_idx=get_pair)
        try:
            PFSingleThetaDualRadioNN(observations).trajectory(
                mean=torch.tensor([[0.0, 0.0]]), std=torch.tensor([[20.0, 0.1]]),
                N=PARTICLES, seed=0, noise_std=torch.tensor([[0.075, 0.001]]),
                steps=steps,
            )
        except BaseException as error:
            if row is not None and row.get("status") != "ok":
                row.update(status="error", error=repr(error))
                if getattr(error, "__notes__", None):
                    row["error_notes"] = error.__notes__
                log.write(json.dumps(row, allow_nan=False) + "\n")
            raise
        finally:
            cleanup_deadline = time.monotonic() + CAPTURE_TIMEOUT_S
            stop_capture.set()
            if pending is not None:
                pending.cancel()
            coordinator.shutdown(wait=True, cancel_futures=True)
            for job in radio_jobs:
                job.cancel()
            # A receiver may outlive its transport timeout. Bound the drain
            # and leave that receiver in charge of its active call.
            _, outstanding = wait(
                [job for job in radio_jobs if not job.done()],
                timeout=max(0, cleanup_deadline - time.monotonic()),
            )
            capture_executor.shutdown(wait=not outstanding, cancel_futures=True)
    completed = [row for row in rows if not row["warmup"]]
    if len(forwards) != len(rows) or len(completed) != args.pairs:
        raise RuntimeError("The live run did not execute every requested pair")
    timing = {}
    for key in (
        "acquisition_ns", "capture_wait_ns", "capture_ready_to_render_ns", "render_record_ns",
        "render_to_pair_ready_ns", "render_to_bearing_ns", "dispatch_to_archive_done_ns",
        "archive_join_wait_ns", "nn_archive_overlap_ns",
        "wrapper_ns", "pf_update_estimate_ns", "elapsed_ns", "schedule_to_bearing_ns",
        "refill_skew_ns", "oldest_host_refill_to_bearing_ns",
    ):
        values = [row[key] / 1e6 for row in completed]
        timing[key.removesuffix("_ns") + "_ms"] = percentiles(values)
    capture_gaps = [
        (b["capture_ready_ns"] - a["capture_ready_ns"]) / 1e6 for a, b in zip(completed, completed[1:])
    ]
    bearing_gaps = [
        (b["finish_ns"] - a["finish_ns"]) / 1e6 for a, b in zip(completed, completed[1:])
    ]
    timing.update(capture_completion_gap_ms=percentiles(capture_gaps),
                  bearing_completion_gap_ms=percentiles(bearing_gaps))
    actual_seconds = (completed[-1]["finish_ns"] - completed[0]["due_ns"]) / 1e9
    return dict(
        counts=dict(warmup=args.warmup, completed=len(completed), error=0),
        forwards=len(forwards), target_hz=args.hz, achieved_hz=len(completed) / actual_seconds,
        capture_completion_hz=1000 * len(capture_gaps) / sum(capture_gaps) if capture_gaps else None,
        bearing_completion_hz=1000 * len(bearing_gaps) / sum(bearing_gaps) if bearing_gaps else None,
        bearing_gaps_over_period=sum(gap * 1e6 > period for gap in bearing_gaps),
        prefetch=int(prefetch), overlap_archive=overlap_archive, audit_features=audit_features,
        pair_poll_ms=PAIR_POLL_SECONDS * 1000,
        target_slots=args.pairs, samples_per_channel=receivers[0].config.buffer_size, timing=timing,
        deadline_met=sum(row["schedule_to_bearing_ns"] <= period for row in completed),
        late_by_period_at_dispatch=sum(row["dispatch_ns"] - row["due_ns"] >= period for row in completed),
        estimated_transport_iq_bytes=sum(radio["transport_iq_bytes"] for row in completed for radio in row["radios"]),
        unique_iq_pairs=len(completed),
        torch_threads=torch.get_num_threads(), nice=os.getpriority(os.PRIO_PROCESS, 0),
        numba_threads=numba.get_num_threads(),
        numba_threading_layer=numba.threading_layer(),
        aten_cpu_capability_environment=os.environ.get("ATEN_CPU_CAPABILITY"),
        torch_cpu_capability=torch.backends.cpu.get_cpu_capability(),
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        pf=dict(particles=PARTICLES, seed=0, dt=1.0, noise_std=[0.075, 0.001]),
    )


def percentiles(values):
    if not values:
        return None
    return dict(zip(
        ("min", "p50", "p95", "p99", "max"), np.percentile(values, (0, 50, 95, 99, 100)).tolist()
    ))


def verify_recording(out):
    count = 0
    with (out / "frames.jsonl").open() as frames, zarr_open_from_lmdb_store_cm(
        str(out / "iq.zarr"), mode="r"
    ) as store:
        archives = [store[f"receivers/r{ridx}/signal_matrix"] for ridx in range(2)]
        for line in frames:
            recorded = json.loads(line)
            if recorded["status"] != "ok":
                raise RuntimeError(f"Recording failed at frame {recorded['frame']}")
            for ridx, radio in enumerate(recorded["radios"]):
                stored = archives[ridx][recorded["frame"]]
                if digest(stored) != radio["iq_sha256"]:
                    raise RuntimeError(f"IQ recording digest differs at {recorded['frame']}, receiver {ridx}")
                count += 1
    return count


def handle_term(_signal, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--dataset-yaml", type=Path, help="relocated frozen capture YAML")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--hz", type=float, default=2)
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--prefetch", type=int, choices=(0, 1), default=0)
    parser.add_argument("--overlap-archive", action="store_true")
    parser.add_argument("--audit-features", action="store_true")
    parser.add_argument("--describe", action="store_true", help="read radio state and check compatibility")
    args = parser.parse_args()
    if os.getpriority(os.PRIO_PROCESS, 0) != 19:
        parser.error("use nice -n 19")
    if not (args.pairs > 0 and args.warmup >= 0 and 0 < args.hz <= 100):
        parser.error("invalid slot count or cadence")
    source_package = Path(spf.__file__).resolve()
    if not source_package.is_relative_to(args.bundle.resolve() / "source" / "spf"):
        raise ValueError(f"SPF resolved outside the staged source: {source_package}")
    numba.set_num_threads(2)
    cfg_path = args.bundle / "model/config.yml"
    weights = args.bundle / "model/checkpoint_e1_s100000.pth"
    capture_path = args.dataset_yaml or args.bundle / "input/capture.yaml"
    manifest = json.loads((args.bundle / "reference/native.json").read_text())
    hashes = {}
    for path, expected in (
        (cfg_path, manifest["config"]["sha256"]),
        (weights, manifest["checkpoint"]["sha256"]),
        (capture_path, manifest["source_yaml_sha256"]),
    ):
        with path.open("rb") as stream:
            actual = file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Frozen input hash mismatch for {path}")
        hashes[path.name] = actual
    config = yaml.safe_load(capture_path.read_text())
    if len(config["receivers"]) != len(DEVICES):
        raise RuntimeError("Expected two receiver configurations")
    args.out.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGTERM, handle_term)
    with ExitStack() as stack:
        receivers = []
        for (uri, serial), raw in zip(DEVICES, config["receivers"]):
            sdr = adi.ad9361(uri=uri)
            try:
                receiver = Receiver(sdr, uri, serial, raw)
            except BaseException:
                PPlus._destroy_iio_sdr(sdr)
                raise
            stack.callback(receiver.close)
            receivers.append(receiver)
        before = [dict(identity=receiver.identity, state=receiver.before) for receiver in receivers]
        write_json(args.out / "radio_before.json", before)
        mismatches = {}
        for field in ("lo", "rf_bandwidth", "sample_rate", "buffer_size", "rx_spacing"):
            values = [getattr(receiver.config, field) for receiver in receivers]
            if values[0] != values[1]:
                mismatches[field] = values
        incompatible = [
            name for name, count in (
                (receiver.identity["uri"], receiver.raw["nelements"]) for receiver in receivers
            ) if count != 2
        ]
        write_json(args.out / "live_admission.json", dict(
            paired_compatible=not (mismatches or incompatible), mismatches=mismatches,
            incompatible_antenna_counts=incompatible,
            phase_register_read_back=False, kernel_buffer_count_read_back=False,
        ))
        if args.describe:
            return
        if mismatches or incompatible:
            raise RuntimeError(
                f"Current receiver settings are incompatible with paired live capture: "
                f"paired metadata {mismatches}, unsupported antenna counts {incompatible}"
            )

        # This metadata copy feeds the live renderer and records the readback.
        # The schema's rx-buffers field is inherited from the frozen YAML.
        config["receivers"] = [receiver.raw for receiver in receivers]
        config.pop("pluto-firmware", None)
        config["collector"]["capture-profile"] = "benchmark_iio_existing_settings"
        config["n-records-per-receiver"] = args.pairs + args.warmup
        config["seconds-per-sample"] = 1 / args.hz
        config["benchmark-heading-deg"] = 0
        yaml_path = args.out / "live_capture.yaml"
        yaml_path.write_text(yaml.safe_dump(config))
        nthetas = yaml.safe_load(cfg_path.read_text())["global"]["nthetas"]
        if nthetas != 65:
            raise RuntimeError(f"Expected a 65-bin checkpoint, got {nthetas}")
        try:
            with v5inferencedataset(
                yaml_fn=str(yaml_path), nthetas=nthetas, gpu=False, paired=True,
                model_config_fn="", skip_fields=["signal_matrix"] + training_only_keys,
                vehicle_type="rover", skip_segmentation=True, skip_detrend=False, max_store_size=3,
            ) as dataset:
                wrapper = v5spfdataset_nn_wrapper(
                    dataset, str(cfg_path), str(weights), inference_cache=None,
                    device="cpu", v4=False, absolute=True,
                )
                if any(value.dtype != torch.float32 for value in wrapper.model.parameters()):
                    raise RuntimeError("Model parameters were not FP32")
                start_status = host_status()
                summary = benchmark(args, config, dataset, wrapper, receivers)
        finally:
            after = [receiver.readback() for receiver in receivers]
            write_json(args.out / "radio_after.json", after)
        summary.update(
            radio_readback_verified=all(not entry.get("error") and not entry["mismatches"] for entry in after),
            host_start=start_status, host_end=host_status(),
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            resolved_spf_init=str(source_package), verified_input_sha256=hashes,
        )
        if not summary["radio_readback_verified"]:
            write_json(args.out / "summary.json", summary)
            raise RuntimeError("Post-run radio state differs from admission readback")
    if args.record:
        summary["verified_recorded_iq_arrays"] = verify_recording(args.out)
        if summary["verified_recorded_iq_arrays"] != 2 * (args.pairs + args.warmup):
            raise RuntimeError("Unexpected recorded IQ array count")
    summary["recorded_and_verified"] = args.record
    summary["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
