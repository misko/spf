"""Pace full-size archived IQ through the frozen Pi render, FP32 model and PF."""

import argparse
from contextlib import ExitStack
from dataclasses import replace
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import platform
import signal
import sys
from threading import local
from types import SimpleNamespace
from unittest.mock import patch

import numba
import numpy as np
import torch
import yaml


SAMPLES = 524_288
FROZEN_FILES = {
    "live.py": "0b462d731496dd51f78c3bede85560e74007a1f0965cec033f18347dfba58195",
    "admission.py": "71dc13682320eaf954e3b949469139a0cbf9ef996009d19116e26effd120451c",
    "queue_adapter.py": "06bf421faec95a896ff16fc240a579fe5da48c7b871b9ecffcddbac657042f83",
    "replay.py": "1d1938259b24fd594536edd33cd8ef3fa13c28f03e650f9dbb44ac2ab71fd11d",
    "io_overlap_run_live.py": "28863c359c83d7bfdd14a18a16143491311bbb148c11a4a93c198c72dbdddc43",
    "handoff.py": "1254314353c2d98cb2421ac49d3aaa40365d9f87a8c613346f3f24ed3507eea3",
    "config.yml": "c15bb160218b80c73a653cc7852e578006353a8f770b907e94c0e20b9c15515f",
    "checkpoint_e1_s100000.pth": "8cc9e0e398ee3cc1f01202e27888ba0ef8be684ac8d079e94983186d99c31564",
}


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def load(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class FixtureReceiver:
    def __init__(self, source, archive, live, handoff, prepare, raw_config):
        self.identity = {"serial": f"archive-r{source.ridx}"}
        self.config = source.config
        self.ridx = source.ridx
        self.now = live.NOW
        self.next_frame = 0
        self.prepare = prepare
        self.make_capture = handoff.DecodedCapture
        mode = raw_config["rx-gain-mode"]
        self.snapshot_config = handoff.SnapshotConfig(
            raw_config["theta-in-pis"], raw_config["antenna-spacing-m"],
            raw_config["f-carrier"], raw_config["bandwidth"], (mode, mode),
        )
        self.snapshots = []
        for source_index, digest in zip(source.indices, source.digests, strict=True):
            iq = np.require(source.archive[source_index], requirements=("O", "C", "A"))
            if iq.shape != (2, SAMPLES) or iq.dtype != np.complex64 or live.digest(iq) != digest:
                raise RuntimeError(f"Unexpected IQ on archive r{self.ridx} at row {source_index}")
            values = {key: column[source_index] for key, column in source.metadata.items()}
            heading = values.pop("heading")
            for count_key, keys in (
                ("gain_observation_count", archive.OBSERVATION_FIELDS),
                ("gain_event_count", archive.EVENT_FIELDS),
            ):
                count = int(values.pop(count_key, 0))
                for key in keys:
                    if key in values:
                        values[key] = values[key][:count]
            values.setdefault("gain_observation_valid", np.empty(0, dtype=np.bool_))
            values.setdefault("gain_event_flags", np.empty(0, dtype=np.uint16))
            modes = tuple(archive.GAIN_MODE_NAMES.get(int(values.pop(key, 255)), "")
                          for key in archive.GAIN_FIELDS)
            if any(modes):
                values["requested_gain_modes"] = modes
            snapshot = live.DataSnapshotV7(signal_matrix=iq, **values)
            snapshot.heading = heading
            self.snapshots.append((int(source_index), str(digest), snapshot))

    def capture(self):
        start = self.now()
        offset = self.next_frame
        self.next_frame += 1
        source_index, digest, original = self.snapshots[offset]
        snapshot = replace(original)
        snapshot.heading = original.heading
        rssi_gain = (*original.rssis, *original.gains)
        prep_begin = self.now()
        if self.prepare is not None:
            capture = self.make_capture(original.signal_matrix, rssi_gain, start, start,
                                        original.system_timestamp, start)
            computed, timing = self.prepare(capture, self.snapshot_config, self.ridx)
            if timing["iq_sha256"] != digest:
                raise RuntimeError(f"Snapshot preparation changed IQ for archive r{self.ridx}")
            # Keep the original capture's metadata. It has real endpoint gain/RSSI
            # information absent in a snapshot built from ordinary IIO.
            snapshot.signal_matrix = computed.signal_matrix
        prep_end = self.now()
        return snapshot, dict(
            archive_frame=offset, source_index=source_index, source_timestamp_s=float(snapshot.system_timestamp),
            start_ns=start, refill_ns=start, metadata_done_ns=prep_begin, buffer_destroyed_ns=start,
            prepared_ns=prep_end, snapshot_ns=prep_end, snapshot_prepare_ns=prep_end - prep_begin,
            capture_unix_s=float(snapshot.system_timestamp), iq_sha256=digest,
            complex64_bytes=snapshot.signal_matrix.nbytes, transport_iq_bytes=0,
            rssis=snapshot.rssis.tolist(), gains=snapshot.gains.tolist(),
            hardware_sample_time_valid=bool(snapshot.sample_time_valid),
        )


def installed_sources(args, stack):
    paths = {name: args.admission / name for name in ("live.py", "admission.py", "queue_adapter.py")}
    paths.update({name: args.qualified / name for name in ("replay.py", "io_overlap_run_live.py")})
    paths["handoff.py"] = args.handoff
    paths.update({name: args.bundle / "model" / name for name in (
        "config.yml", "checkpoint_e1_s100000.pth",
    )})
    actual = {name: hash_file(path) for name, path in paths.items()}
    if actual != FROZEN_FILES:
        raise RuntimeError(f"Frozen runner or model identity changed: {actual}")
    sys.path.insert(0, str(args.admission))
    live = load("frozen_admission_live", paths["live.py"])
    load("io_overlap_run_live", paths["io_overlap_run_live.py"])
    archive = load("frozen_archive_replay", paths["replay.py"])
    handoff = load("frozen_handoff", paths["handoff.py"])
    if Path(live.spf.__file__).resolve() != args.source / "spf/__init__.py":
        raise RuntimeError("SPF was imported from outside the nominated source tree")
    for name, digest in live.PROMOTED_SOURCE.items():
        actual[name] = hash_file(args.source / "spf/dataset" / name)
        if actual[name] != digest:
            raise RuntimeError(f"Promoted {name} differs from the frozen source")
    period = 1_000_000_000 // args.hz
    admission = sys.modules["admission"]
    window = admission.Window

    class PacedWindow(window):
        def __init__(self, *params, **options):
            super().__init__(*params, period_ns=period, **options)

    stack.enter_context(patch.object(live, "Window", PacedWindow))
    stack.enter_context(patch.object(live, "PERIOD_NS", period))
    # A cold JIT can finish the first render long after the warmup admissions close.
    for module in (admission, live):
        stack.enter_context(patch.object(module, "DRAIN_TIMEOUT_NS", 40_000_000_000))

    pose = local()
    collector = live.DroneDataCollectorRawV7
    original = collector.write_to_record_matrix
    pose_reader = SimpleNamespace(get_position_bearing_and_time=lambda: pose.value)

    def write_at_archived_pose(writer, ridx, index, snapshot):
        pose.value = archive.pose_for_snapshot(snapshot)
        writer.position_controller = pose_reader
        return original(writer, ridx, index, snapshot)

    stack.enter_context(patch.object(collector, "write_to_record_matrix", write_at_archived_pose))

    def radio_forbidden(*_args, **_kwargs):
        raise RuntimeError("This replay must never open a radio")

    stack.enter_context(patch.object(live.iio, "Context", radio_forbidden))
    stack.enter_context(patch.object(live.adi, "ad9361", radio_forbidden))
    return live, archive, handoff, actual


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = ("admission", "qualified", "handoff", "bundle", "source", "out")
    for key in paths:
        parser.add_argument(f"--{key}", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--hz", type=int, choices=(4, 5), required=True)
    parser.add_argument("--ticks", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--snapshot", type=lambda value: Path(value).resolve())
    parser.add_argument("--stage", choices=("ready", "stock", "owned", "inference"), default="ready")
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if os.getpriority(os.PRIO_PROCESS, 0) != 19 or args.ticks < 2 or args.warmup < 2:
        parser.error("Use nice +19 with at least two warmup pairs and two paced ticks")
    if args.stage in {"owned", "inference"} and args.snapshot is None:
        parser.error("--snapshot is required for owned and inference snapshot modes")
    if args.stage == "inference" and args.record:
        parser.error("Recording requires full snapshot preparation")
    args.audit_features = True
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    numba.set_num_threads(2)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    capacity = args.warmup + args.ticks
    with ExitStack() as stack:
        live, archive, handoff, hashes = installed_sources(args, stack)
        if args.stage == "stock":
            prepare = lambda *params: handoff.prepare_snapshot(live, *params)
        elif args.stage in {"owned", "inference"}:
            snapshot = load("oneblock_snapshot", args.snapshot)
            hashes["candidate_snapshot.py"] = hash_file(args.snapshot)
            prepare = lambda *params: snapshot.prepare_snapshot(
                live, *params, mode=args.stage, record=args.record,
            )
        else:
            prepare = None
        hashes.update(archive.verify_identities(args.bundle))
        args.out.mkdir(parents=True, exist_ok=False)
        config_path = args.bundle / "input/capture.yaml"
        config = yaml.safe_load(config_path.read_text())
        if any((rx["buffer-size"], rx["nelements"]) != (SAMPLES, 2) for rx in config["receivers"]):
            raise RuntimeError("Expected full two-channel archived IQ")
        config["n-records-per-receiver"] = capacity
        indices, timestamps, iq_hashes = archive.load_reference(args.bundle, capacity)
        preload_start = live.NOW()
        with archive.zarr_open_from_lmdb_store_cm(str(args.bundle / "input/capture.zarr"), mode="r") as store:
            sources = [
                archive.ArchiveReceiver(store[f"receivers/r{ridx}"], ridx, indices[:, ridx], timestamps[:, ridx],
                                        iq_hashes[:, ridx], SAMPLES, audit=False)
                for ridx in range(2)
            ]
            receivers = [FixtureReceiver(source, archive, live, handoff, prepare, raw)
                         for source, raw in zip(sources, config["receivers"], strict=True)]
        preload_end = live.NOW()

        cfg = args.bundle / "model/config.yml"
        weights = args.bundle / "model/checkpoint_e1_s100000.pth"
        dataset = stack.enter_context(live.open_dataset(
            "thread", yaml_fn=str(config_path), nthetas=65, gpu=False, paired=True,
            model_config_fn="", skip_fields=["signal_matrix"] + live.training_only_keys,
            vehicle_type="rover", skip_segmentation=True, skip_detrend=False, max_store_size=3,
        ))
        wrapper = live.v5spfdataset_nn_wrapper(
            dataset, str(cfg), str(weights), inference_cache=None, device="cpu", v4=False, absolute=True,
        )
        if {(str(value.device), str(value.dtype)) for value in wrapper.model.parameters()} != {("cpu", "torch.float32")}:
            raise RuntimeError("Expected the frozen CPU FP32 model")
        rendered = [[], []]
        original_render = dataset.render_session

        def digest_with_empty(array):
            array = np.asarray(array)
            return live.digest(array) if array.size else sha256(b"").hexdigest()

        def render(ridx, data):
            result = original_render(ridx, data)
            rendered[ridx].append({key: archive.field_digest(value) for key, value in result.items()})
            return result

        stack.enter_context(patch.object(archive.run_live, "digest", digest_with_empty))
        stack.enter_context(patch.object(dataset, "render_session", render))
        summary = live.benchmark(args, config, dataset, wrapper, receivers)
        summary["queue"] = live.queue_details(dataset, "thread")
    frames = read_rows(args.out / "frames.jsonl")
    if not all(len(values) == len(frames) for values in rendered):
        raise RuntimeError("Expected one render per receiver for every PF estimate")
    if args.record:
        summary["archive"] = live.verify_recording(args.out, capacity, len(frames))
    elif (args.out / "iq.zarr").exists():
        raise RuntimeError("Recording off created an archive")
    live.write_json(args.out / "rendered_fields.json", rendered)
    summary.update(
        architecture=platform.machine(), cpu_affinity=sorted(os.sched_getaffinity(0)),
        torch_version=torch.__version__, numpy_version=np.__version__,
        source_sha256=hashes, archive_path=str(args.bundle / "input/capture.zarr"),
        archive_manifest_sha256=hash_file(args.bundle / "reference/native.npz"),
        archive_fixture_pairs_preloaded=capacity, archive_fixture_load_ns=preload_end - preload_start,
        archive_bytes_per_pair=2 * 2 * SAMPLES * np.dtype(np.complex64).itemsize,
        archive_reads_and_hash_validation_before_clock=True, radio_contexts_opened=0,
        record=args.record, snapshot_stage=args.stage, target_hz=args.hz,
        archived_pose_and_rf_metadata_preserved=True,
        snapshot_note=(
            "Archived snapshot ready. No snapshot preparation is timed."
            if args.stage == "ready" else
            "Real ordinary-IIO snapshot preparation runs in tick. IQ feeds the renderer and archived RF metadata "
            "and pose are supplied separately."
        ),
    )
    live.write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
