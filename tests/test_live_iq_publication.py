from queue import Queue

import numpy as np
import pytest
import torch

from spf.dataset import spf_dataset
from spf.rf import precompute_steering_vectors


@pytest.mark.parametrize(
    "skip_fields",
    [None, [], ["signal_matrix"]],
    ids=["default", "include-iq", "skip-iq"],
)
def test_live_iq_publication_preserves_rendered_features(monkeypatch, skip_fields):
    dataset = spf_dataset.v5inferencedataset.__new__(spf_dataset.v5inferencedataset)
    dataset.incoming_queue = Queue()
    dataset.skip_fields = (
        spf_dataset.normalize_skip_fields(skip_fields)
        + spf_dataset.segmentation_based_keys
    )
    dataset.skip_segmentation = True
    dataset.skip_detrend = True
    dataset.gpu = False
    dataset.target_ntheta = 7
    dataset.windows_per_snapshot = 256
    dataset.target_dtype = torch.float32
    dataset.distance_normalization = 1000
    dataset.rx_wavelength_spacing = 0.4
    dataset.vehicle_type = "rover"
    dataset.sdr_device_type = spf_dataset.SDRDEVICE.PLUTO
    steering = precompute_steering_vectors(
        receiver_positions=np.array([[0, 0], [0.05, 0]]),
        carrier_frequency=2.4e9,
        spacing=dataset.target_ntheta,
    )
    dataset.steering_vectors = [steering, steering]

    samples = 2 * spf_dataset.DEFAULT_SEGMENT_ARGS["window_size"]
    phase = 0.13 * np.arange(samples)
    iq = (100 * np.exp(1j * np.stack((phase, phase + 0.4)))).astype(np.complex64)
    iq_bytes = iq.tobytes()
    raw = {
        "signal_matrix": iq[None, None],
        "system_timestamp": 123.5,
        "rx_theta_in_pis": 0.25,
        "rx_heading_in_pis": 0.5,
        "rx_spacing": 0.05,
        "rx_lo": 2.4e9,
        "rx_bandwidth": 300_000,
        "gains": np.array([1.5, 2.5], dtype=np.float32),
        "avg_phase_diff": np.array([[[-0.4, -0.4]]], dtype=np.float32),
    }

    segment_session = spf_dataset.segment_session
    received_iq = []

    def record_iq(signal_matrix, **kwargs):
        received_iq.append(
            (signal_matrix.shape, signal_matrix.dtype, signal_matrix.tobytes())
        )
        return segment_session(signal_matrix, **kwargs)

    def tensor_signature(value):
        return type(value), value.shape, value.dtype, value.numpy().tobytes()

    render_session = dataset.render_session
    rendered_mappings = []
    rendered_signatures = {}

    def record_rendered(receiver, data):
        rendered = render_session(receiver, data)
        rendered_mappings.append(rendered)
        rendered_signatures.update(
            {key: tensor_signature(value) for key, value in rendered.items()}
        )
        return rendered

    monkeypatch.setattr(spf_dataset, "segment_session", record_iq)
    monkeypatch.setattr(dataset, "render_session", record_rendered)

    dataset.write_to_idx(23, 1, raw)

    frame, receiver, published = dataset.incoming_queue.get_nowait()
    assert (frame, receiver) == (23, 1)
    assert dataset.incoming_queue.empty()
    assert received_iq == [(iq.shape, iq.dtype, iq_bytes)]
    [rendered] = rendered_mappings
    expected_iq = (torch.Tensor, (1, 1, 2, samples), torch.complex64, iq_bytes)
    assert tensor_signature(raw["signal_matrix"]) == expected_iq
    assert tensor_signature(rendered["signal_matrix"]) == expected_iq

    assert {
        "windowed_beamformer",
        "all_windows_stats",
        "avg_phase_diff",
        "system_timestamp",
        "receiver_idx",
        "y_rad_binned",
        "craft_y_rad_binned",
    } <= published.keys()
    if skip_fields == ["signal_matrix"]:
        assert "signal_matrix" not in published
        rendered_signatures.pop("signal_matrix")
    else:
        assert tensor_signature(published["signal_matrix"]) == expected_iq
        assert "abs_signal_and_phase_diff" in published
    assert {key: tensor_signature(value) for key, value in published.items()} == (
        rendered_signatures
    )
