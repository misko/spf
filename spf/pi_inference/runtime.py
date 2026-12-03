"""Render decoded pairs and stream the existing causal north-bearing filter."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import count
import json
from math import isfinite
import sys
from tempfile import NamedTemporaryFile
from time import monotonic_ns
from typing import TYPE_CHECKING

import numba
import numpy as np
import torch
import yaml

from spf.dataset.spf_dataset import training_only_keys, v5inferencedataset
from spf.dataset.spf_nn_dataset_wrapper import v5spfdataset_nn_wrapper
from spf.filters.particle_dual_radio_nn_filter import PFSingleThetaDualRadioNN
from spf.scripts.train_utils import load_config_from_fn

if TYPE_CHECKING:
    from spf.pi_inference.sources import CapturedPair


PARTICLES = 32768
SEED = 0
ARCHIVE_ONLY = {"avg_phase_diff", "iq_power_dbfs", "signal_matrix"}
RENDERED_FEATURES = ("windowed_beamformer", "all_windows_stats")
SOURCE_KEYS = (
    "system_timestamp",
    "rssis",
    "gains",
    "gps_long",
    "gps_lat",
    "gps_timestamp",
    "rx_theta_in_pis",
    "rx_spacing",
    "rx_lo",
    "rx_bandwidth",
)


def _array_digest(value):
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        value = value.detach().numpy()
    array = np.asarray(value)
    return [array.dtype.str, list(array.shape), sha256(array.tobytes()).hexdigest()]


def _mapping_digest(mapping):
    payload = {key: _array_digest(value) for key, value in mapping.items()}
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class _RenderedPair:
    """A single ordered pair for the realtime model wrapper's dataset interface."""

    realtime = True
    paired = True

    def __init__(self):
        self.index = None
        self.sample = None

    def __getitem__(self, index):
        if index != self.index:
            raise IndexError(index)
        return self.sample


class PairInference:
    absolute = True

    def __init__(self, renderer, wrapper, dataset, render_workers, audit):
        self.renderer = renderer
        self.wrapper = wrapper
        self.dataset = dataset
        self.render_workers = render_workers
        self.audit = audit
        self.frame = count()
        self.filter = PFSingleThetaDualRadioNN(self)
        self.estimates = self.filter.iter_trajectory(
            mean=torch.tensor([[0.0, 0.0]]),
            std=torch.tensor([[20.0, 0.1]]),
            N=PARTICLES,
            seed=SEED,
            noise_std=torch.tensor([[0.075, 0.001]]),
            indices=count(),
        )
        self.pair = None
        self.row = None

    def capture_forward(self, _model, inputs, heads):
        self.row["model_inputs"] = _mapping_digest(inputs[0])
        self.row["heads"] = {key: _array_digest(value) for key, value in heads.items()}

    def _render(self, receiver, snapshot):
        matrix = snapshot.signal_matrix
        expected_samples = self.renderer.rx_configs[receiver].buffer_size
        if (
            not isinstance(matrix, np.ndarray)
            or matrix.dtype != np.complex64
            or matrix.shape != (2, expected_samples)
            or not matrix.flags.c_contiguous
        ):
            raise ValueError(
                f"receiver {receiver} requires a contiguous complex64 (2, {expected_samples}) IQ block"
            )
        # Keep the snapshot's owned IQ and copy only small dataclass metadata.
        raw = asdict(replace(snapshot, signal_matrix=None))
        raw["signal_matrix"] = matrix.reshape(1, 1, *matrix.shape)
        rendered = self.renderer.render_session(receiver, raw)
        rendered.pop("signal_matrix")
        return rendered

    def get_inference_for_idx(self, frame):
        pending = [
            self.render_workers.submit(self._render, receiver, snapshot)
            for receiver, snapshot in enumerate(self.pair.snapshots)
        ]
        rendered = [pending_radio.result() for pending_radio in pending]
        if self.audit:
            self.row["rendered_features"] = [
                {key: _array_digest(sample[key]) for key in RENDERED_FEATURES}
                for sample in rendered
            ]
            self.row["rendered_record"] = [
                _mapping_digest(
                    {key: value for key, value in sample.items() if key not in ARCHIVE_ONLY}
                )
                for sample in rendered
            ]
        self.dataset.index = frame
        self.dataset.sample = rendered
        annotated = self.wrapper.get_inference_for_idx(frame)
        if self.audit:
            self.row["north_likelihoods"] = [
                _mapping_digest({key: sample[key] for key in ("single", "paired")})
                for sample in annotated
            ]
        return annotated

    def process(self, pair: "CapturedPair"):
        if len(pair.snapshots) != 2:
            raise ValueError("bearing inference requires exactly two receiver snapshots")
        frame = next(self.frame)
        self.pair = pair
        self.row = dict(
            frame=frame,
            pair_index=pair.index,
            heading_source=pair.heading_source,
            source=[
                self._source_row(
                    snapshot,
                    pair.index if pair.source_indices is None else pair.source_indices[receiver],
                    None if pair.timestamps_valid is None else pair.timestamps_valid[receiver],
                )
                for receiver, snapshot in enumerate(pair.snapshots)
            ],
        )
        if pair.scheduled_monotonic_ns is not None:
            self.row["scheduled_monotonic_ns"] = pair.scheduled_monotonic_ns
            self.row["ready_monotonic_ns"] = pair.ready_monotonic_ns
        try:
            estimate = next(self.estimates)
            self.row["estimated_at_monotonic_ns"] = monotonic_ns()
            mean, variance = estimate["mu"], estimate["var"]
            self.row["mean"] = mean.tolist()
            self.row["variance"] = variance.tolist()
            if self.audit:
                self.row["estimate"] = [_array_digest(mean), _array_digest(variance)]
                self.row["particles_and_weights"] = [
                    _array_digest(self.filter.particles),
                    _array_digest(self.filter.weights),
                ]
            return self.row
        finally:
            self.pair = None
            self.row = None
            self.dataset.sample = None

    def _source_row(self, snapshot, index, timestamp_valid):
        heading = getattr(snapshot, "heading", snapshot.rx_heading_in_pis * 180.0)
        timestamp = float(snapshot.system_timestamp)
        if timestamp_valid is None:
            timestamp_valid = isfinite(timestamp) and timestamp > 0
        source = dict(
            index=int(index),
            system_timestamp=timestamp if isfinite(timestamp) else None,
            system_timestamp_valid=bool(timestamp_valid),
            heading_deg=float(heading),
            heading_in_pis=float(snapshot.rx_heading_in_pis),
            rx_theta_in_pis=float(snapshot.rx_theta_in_pis),
            rx_spacing=float(snapshot.rx_spacing),
            rx_lo=float(snapshot.rx_lo),
            rx_bandwidth=float(snapshot.rx_bandwidth),
        )
        if self.audit:
            metadata = {key: getattr(snapshot, key) for key in SOURCE_KEYS}
            metadata["heading"] = heading
            source["metadata"] = _mapping_digest(metadata)
            source["sha256"] = sha256(memoryview(snapshot.signal_matrix).cast("B")).hexdigest()
        return source


@contextmanager
def open_inference(capture_config, model_config, checkpoint, *, audit=False):
    """Open a CPU-only renderer, FP32 checkpoint and independent PF state."""
    config = load_config_from_fn(model_config)
    if config["global"]["nthetas"] != 65:
        raise ValueError("Pi inference requires a paired checkpoint with 65 angle bins")

    with NamedTemporaryFile(mode="w", suffix=".yaml") as capture_yaml:
        yaml.safe_dump(capture_config, capture_yaml)
        capture_yaml.flush()
        renderer = v5inferencedataset(
            yaml_fn=capture_yaml.name,
            nthetas=65,
            paired=True,
            gpu=False,
            skip_fields=["signal_matrix", *training_only_keys],
            skip_detrend=False,
            skip_segmentation=True,
            vehicle_type="rover",
        )

    try:
        dataset = _RenderedPair()
        wrapper = v5spfdataset_nn_wrapper(
            dataset,
            str(model_config),
            str(checkpoint),
            inference_cache=None,
            device="cpu",
            v4=False,
            absolute=True,
        )
        if any(
            parameter.is_floating_point() and parameter.dtype != torch.float32
            for parameter in wrapper.model.parameters()
        ):
            raise ValueError("Pi inference requires FP32 model execution")
        if set(wrapper.keys_to_get) & ARCHIVE_ONLY:
            raise ValueError("the checkpoint requires archive-only features")
        with ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="pi-render",
            initializer=numba.set_num_threads,
            initargs=(min(2, numba.config.NUMBA_NUM_THREADS),),
        ) as workers:
            inference = PairInference(renderer, wrapper, dataset, workers, audit)
            hook = wrapper.model.register_forward_hook(inference.capture_forward) if audit else None
            try:
                yield inference
            finally:
                inference.estimates.close()
                if hook is not None:
                    hook.remove()
    finally:
        # The legacy realtime dataset prints its shutdown status. Its queue is
        # idle here because only render_session is used by the paired runner.
        with redirect_stdout(sys.stderr):
            renderer.close()
        renderer.incoming_queue.close()
