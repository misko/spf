"""Feed capture-native archived IQ through the paired live benchmark."""

import argparse
from contextlib import ExitStack
from dataclasses import fields
from hashlib import file_digest
from inspect import getfile
import json
import os
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import patch

import numba
import numpy as np
import torch
import yaml

import io_overlap_run_live as run_live
import spf
from spf.data_collector import DataSnapshotV7
from spf.dataset.spf_dataset import training_only_keys, v5inferencedataset
from spf.dataset.spf_nn_dataset_wrapper import v5spfdataset_nn_wrapper
from spf.direct_radio.gain_control import GAIN_MODE_CODES
from spf.rf import get_avg_phase_fast2
from spf.scripts.zarr_utils import zarr_open_from_lmdb_store_cm

OBSERVATION_FIELDS = (
    "gain_observation_sample_bounds", "gain_observation_index", "gain_observation_db",
    "gain_observation_valid", "gain_observation_read_duration_ns",
)
EVENT_FIELDS = ("gain_event_sample_sequence", "gain_event_flags")
GAIN_FIELDS = ("requested_gain_mode_rx1", "requested_gain_mode_rx2")
GAIN_MODE_NAMES = {value: name for name, value in GAIN_MODE_CODES.items()}
SNAPSHOT_FIELDS = {field.name for field in fields(DataSnapshotV7)}


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def field_digest(value):
    if value is None:
        return ["NoneType"]
    kind = f"{type(value).__module__}.{type(value).__qualname__}"
    if isinstance(value, torch.Tensor):
        value = value.detach().numpy()
    array = np.asarray(value)
    if array.dtype.hasobject:
        raise TypeError(f"Unsupported field {type(value)}")
    return [kind, str(array.dtype), list(array.shape), run_live.digest(array)]


def pose_for_snapshot(snapshot):
    return {
        "heading": snapshot.heading,
        "gps": (snapshot.gps_long, snapshot.gps_lat),
        "gps_time": snapshot.gps_timestamp,
    }


class ArchiveReceiver:
    def __init__(self, radio, ridx, indices, timestamps, digests, samples, audit):
        self.ridx = ridx
        self.archive = radio["signal_matrix"]
        self.config = SimpleNamespace(buffer_size=samples)
        ancillary = {"heading", "gain_observation_count", "gain_event_count", *GAIN_FIELDS}
        keys = set(radio.array_keys()) & (SNAPSHOT_FIELDS | ancillary)
        self.metadata = {name: radio[name][:] for name in sorted(keys - {"signal_matrix"})}
        self.indices = indices
        self.digests = digests
        self.audit = audit
        self.next_frame = 0
        if self.archive.shape[1:] != (2, samples) or self.archive.dtype != np.complex64:
            raise ValueError(f"Unexpected archive IQ shape or dtype for receiver {ridx}")
        np.testing.assert_array_equal(self.metadata["system_timestamp"][indices], timestamps)

    def capture(self):
        frame = self.next_frame
        self.next_frame += 1
        source_index = int(self.indices[frame])
        start = run_live.NOW()
        iq = self.archive[source_index]
        refill = run_live.NOW()
        values = {key: column[source_index] for key, column in self.metadata.items()}
        heading = values.pop("heading")
        for count_key, data_keys in (
            ("gain_observation_count", OBSERVATION_FIELDS),
            ("gain_event_count", EVENT_FIELDS),
        ):
            count = int(values.pop(count_key, 0))
            for key in data_keys:
                if key in values:
                    values[key] = values[key][:count]
        values.setdefault("gain_observation_valid", np.empty(0, dtype=np.bool_))
        values.setdefault("gain_event_flags", np.empty(0, dtype=np.uint16))
        modes = tuple(GAIN_MODE_NAMES.get(int(values.pop(key, 255)), "") for key in GAIN_FIELDS)
        if any(modes):
            values["requested_gain_modes"] = modes
        metadata_done = run_live.NOW()
        if not np.isfinite(iq).all():
            raise ValueError(f"Nonfinite IQ at frame {frame} receiver {self.ridx}")
        iq_digest = run_live.digest(iq)
        if iq_digest != self.digests[frame]:
            raise ValueError(f"Source IQ digest mismatch at frame {frame} receiver {self.ridx}")
        phase_start = run_live.NOW()
        phase = get_avg_phase_fast2(iq)
        phase_done = run_live.NOW()
        snapshot = DataSnapshotV7(signal_matrix=iq, **values)
        snapshot.heading = heading
        radio = dict(
            source_index=source_index, source_timestamp_s=float(snapshot.system_timestamp),
            start_ns=start, refill_ns=refill, metadata_done_ns=metadata_done,
            buffer_destroyed_ns=refill, prepared_ns=phase_done, snapshot_ns=run_live.NOW(),
            archive_read_ns=refill - start, archive_metadata_ns=metadata_done - refill,
            archive_iq_validation_ns=phase_start - metadata_done,
            phase_kernel_ns=phase_done - phase_start,
            phase_sha256=run_live.digest(phase),
            archived_phase_sha256=run_live.digest(snapshot.avg_phase_diff),
            iq_sha256=iq_digest, complex64_bytes=iq.nbytes, transport_iq_bytes=0,
            rssis=snapshot.rssis.tolist(), gains=snapshot.gains.tolist(),
            hardware_sample_time_valid=bool(snapshot.sample_time_valid),
        )
        if self.audit:
            radio["source_metadata_sha256"] = {
                key: field_digest(value) for key, value in values.items()
            }
            radio["source_metadata_sha256"]["heading"] = field_digest(heading)
        return snapshot, radio


def load_reference(bundle, count):
    with np.load(bundle / "reference/native.npz", allow_pickle=False) as ref:
        frames = ref["frame_indices"]
        if len(frames) < count:
            raise ValueError(f"Requested {count} distinct pairs; reference has {len(frames)}")
        np.testing.assert_array_equal(frames[:count], np.arange(count))
        return tuple(ref[key][:count] for key in ("source_indices", "source_timestamps", "iq_sha256"))


def verify_recorded_metadata(path, receivers):
    checked = {}
    with zarr_open_from_lmdb_store_cm(str(path), mode="r") as recording:
        for receiver in receivers:
            ridx = receiver.ridx
            written = recording[f"receivers/r{ridx}"]
            keys = sorted(set(receiver.metadata) & set(written.array_keys()))
            for key in keys:
                original = np.ascontiguousarray(receiver.metadata[key][receiver.indices])
                copied = np.ascontiguousarray(written[key][:])
                if original.dtype != copied.dtype or original.shape != copied.shape:
                    raise ValueError(f"Recorded {key} representation differs for receiver {ridx}")
                if run_live.digest(original) != run_live.digest(copied):
                    raise ValueError(f"Recorded {key} digest differs for receiver {ridx}")
            checked[f"r{ridx}"] = keys
    return checked


def add_archive_audit(stack, args, dataset, wrapper):
    count = args.warmup + args.pairs
    rendered = [[None for _ in range(count)] for _ in range(2)]
    craft = []
    original_render = dataset.render_session

    def render(ridx, data):
        index = len(craft)
        result = original_render(ridx, data)
        if rendered[ridx][index] is not None:
            raise RuntimeError(f"Receiver {ridx} rendered frame {index} more than once")
        rendered[ridx][index] = {key: field_digest(value) for key, value in result.items()}
        return result

    def after_forward(_model, _inputs, output):
        craft.append({
            key: output[key].detach().numpy().copy().reshape(2, -1)
            for key in ("single", "paired")
        })

    def save_audit():
        if len(craft) == count and all(value is not None for radio in rendered for value in radio):
            run_live.write_json(args.out / "rendered_fields.json", rendered)
            np.savez(
                args.out / "craft_likelihoods.npz",
                **{key: np.stack([row[key] for row in craft]) for key in ("single", "paired")},
            )

    stack.enter_context(patch.object(dataset, "render_session", new=render))
    stack.callback(wrapper.model.register_forward_hook(after_forward).remove)
    stack.callback(save_audit)


def verify_identities(bundle):
    manifest = json.loads((bundle / "reference/native.json").read_text())
    expected = {
        "input/capture.yaml": manifest["source_yaml_sha256"],
        "model/config.yml": manifest["config"]["sha256"],
        "model/checkpoint_e1_s100000.pth": manifest["checkpoint"]["sha256"],
    }
    for name, digest in expected.items():
        if hash_file(bundle / name) != digest:
            raise ValueError(f"Frozen input digest mismatch for {name}")
    return expected


def main(dataset_factory=v5inferencedataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pairs", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--hz", type=float, default=2)
    parser.add_argument("--prefetch", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--audit-features", action="store_true")
    args = parser.parse_args()
    if os.getpriority(os.PRIO_PROCESS, 0) != 19 or args.pairs < 2 or args.warmup < 0 or args.hz <= 0:
        parser.error("Use nice +19, positive cadence, at least two measured pairs and a nonnegative warmup.")
    source_path = Path(spf.__file__).resolve()
    dataset_path = Path(getfile(v5inferencedataset)).resolve()
    expected_source = args.source.resolve() / "spf"
    if not all(path.is_relative_to(expected_source) for path in (source_path, dataset_path)):
        raise ValueError("SPF imported from outside the stated frozen source")
    numba.set_num_threads(2)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    signal.signal(signal.SIGTERM, run_live.handle_term)
    input_hashes = verify_identities(args.bundle)
    count = args.warmup + args.pairs
    indices, timestamps, expected_iq = load_reference(args.bundle, count)
    capture_path = args.bundle / "input/capture.yaml"
    config = yaml.safe_load(capture_path.read_text())
    config["n-records-per-receiver"] = count
    model_config = args.bundle / "model/config.yml"
    checkpoint = args.bundle / "model/checkpoint_e1_s100000.pth"
    nthetas = int(yaml.safe_load(model_config.read_text())["global"]["nthetas"])
    args.out.mkdir(parents=True, exist_ok=False)
    archive_path = args.bundle / "input/capture.zarr"

    with ExitStack() as stack:
        archive = stack.enter_context(zarr_open_from_lmdb_store_cm(str(archive_path), mode="r"))
        receivers = [
            ArchiveReceiver(
                archive[f"receivers/r{ridx}"], ridx, indices[:, ridx], timestamps[:, ridx],
                expected_iq[:, ridx], int(config["receivers"][ridx]["buffer-size"]), args.audit_features,
            )
            for ridx in range(2)
        ]
        dataset = stack.enter_context(
            dataset_factory(
                yaml_fn=str(capture_path), nthetas=nthetas, gpu=False, paired=True,
                skip_fields=["signal_matrix"] + training_only_keys, vehicle_type="rover",
                skip_segmentation=True, skip_detrend=False, max_store_size=3,
            )
        )
        wrapper = v5spfdataset_nn_wrapper(
            dataset, str(model_config), str(checkpoint), None, device="cpu", v4=False, absolute=True,
        )
        if {(str(value.device), str(value.dtype)) for value in wrapper.model.parameters()} != {("cpu", "torch.float32")}:
            raise ValueError("Expected the original CPU FP32 model")
        steering_hashes = [run_live.digest(value) for value in dataset.steering_vectors]
        if args.audit_features:
            add_archive_audit(stack, args, dataset, wrapper)
        start_status = run_live.host_status()
        summary = run_live.benchmark(args, config, dataset, wrapper, receivers, pose_for_snapshot=pose_for_snapshot)
        end_status = run_live.host_status()

    if [receiver.next_frame for receiver in receivers] != [count, count]:
        raise ValueError("Archive reads differ from the number of requested pairs")
    if args.record:
        verified = run_live.verify_recording(args.out)
        if verified != 2 * count:
            raise ValueError("Unexpected number of recorded IQ arrays")
        summary["verified_recorded_iq_arrays"] = verified
        summary["verified_recorded_metadata"] = verify_recorded_metadata(args.out / "iq.zarr", receivers)
    summary.update(
        mode="capture_native_recorded_iq_replay", archive=str(archive_path.resolve()),
        radio_contexts_opened=0, original_metadata_in_writer=True,
        recorded_and_verified=args.record, audit_features=args.audit_features,
        phase_audit="Computed and hashed at acquisition. The writer receives the archived phase.",
        live_acquisition_included=False, resolved_spf_init=str(source_path),
        dataset_source_file=str(dataset_path), dataset_sha256=hash_file(dataset_path),
        rf_sha256=hash_file(source_path.parent / "rf.py"),
        get_avg_phase_fast2_nogil=bool(get_avg_phase_fast2.targetoptions.get("nogil", False)),
        verified_input_sha256=input_hashes, steering_sha256=steering_hashes,
        host_start=start_status, host_end=end_status, cpu_affinity=sorted(os.sched_getaffinity(0)),
    )
    run_live.write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
