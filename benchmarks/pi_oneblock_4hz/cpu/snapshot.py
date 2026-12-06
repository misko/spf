"""Prepare owned ordinary-IIO IQ for the one-block benchmark."""

from dataclasses import fields
from time import monotonic_ns

import numpy as np

from spf.sdrpluto.sdr_controller import PlutoRxBuffer


SAMPLES = 524_288
ARCHIVE_STATISTICS = ("avg_phase_diff", "iq_power_dbfs")


def validate_iq(matrix, rssi_gain, receiver_index):
    if (type(matrix) is not np.ndarray or not matrix.flags.owndata or matrix.base is not None
            or not matrix.flags.c_contiguous or matrix.dtype != np.complex64 or matrix.shape != (2, SAMPLES)):
        raise RuntimeError(f"Expected owned, contiguous complex64 IQ on receiver {receiver_index}")
    if not np.isfinite(matrix).all() or not np.isfinite(rssi_gain).all():
        raise RuntimeError("Nonfinite IQ, RSSI or gain")
    for channel in matrix:
        if np.ptp(channel.real) == 0 or np.ptp(channel.imag) == 0:
            raise RuntimeError(f"Constant IQ component on receiver {receiver_index}")


def archive_statistics(runner, matrix):
    # Keep the legacy complex64 arithmetic and reduction order. The validated
    # matrix already has the dtype the collector previously copied it into.
    power = np.mean(np.abs(matrix) ** 2, axis=1)
    with np.errstate(divide="ignore"):
        power_dbfs = (10.0 * np.log10(power / (2.0 * (2048.0**2)))).astype(np.float32)
    return runner.get_avg_phase_fast2(matrix), power_dbfs


def prepare_snapshot(runner, capture, config, receiver_index, *, mode="owned", record=False):
    if mode not in ("owned", "inference"):
        raise ValueError(f"Unknown snapshot mode {mode!r}")
    if mode == "inference" and record:
        raise ValueError("Inference snapshot mode requires recording to be disabled")

    matrix, rssi_gain = capture.matrix, capture.rssi_gain
    validate_iq(matrix, rssi_gain, receiver_index)
    prepared_ns = monotonic_ns()
    phase, power_dbfs = (None, None) if mode == "inference" else archive_statistics(runner, matrix)
    rssis, gains = rssi_gain[:2], rssi_gain[2:]
    # The ordinary IIO path only reads aggregate RSSI and gain. Reuse the
    # standard buffer's empty gain-series and unknown sample-time defaults.
    buffer = PlutoRxBuffer(
        signal_matrix=matrix,
        rssis=np.asarray(rssis, dtype=np.float64),
        gains=np.asarray(gains, dtype=np.float64),
        gain_index_start=np.full(2, 0xFF, dtype=np.uint8),
        gain_index_end=np.full(2, 0xFF, dtype=np.uint8),
        gain_metadata_valid=False,
        gain_endpoints_equal=np.zeros(2, dtype=np.bool_),
        gain_metadata_flags=0,
        stream_id=0,
        buffer_sequence=0,
        sample_sequence=0,
        gain_start_read_duration_ns=0,
        gain_end_read_duration_ns=0,
        first_gain_change_sample=np.full(2, -1, dtype=np.int32),
        iq_power_dbfs=power_dbfs,
        gain_db_start=np.asarray(gains, dtype=np.float32),
        gain_db_end=np.asarray(gains, dtype=np.float32),
        rssi_db_start=np.asarray(rssis, dtype=np.float32),
        rssi_db_end=np.asarray(rssis, dtype=np.float32),
        rssi_metadata_valid=False,
        rssi_start_read_duration_ns=0,
        rssi_end_read_duration_ns=0,
    )
    snapshot = runner.DataSnapshotV7(
        **{field.name: getattr(buffer, field.name) for field in fields(runner.DataSnapshotV7)
           if hasattr(buffer, field.name) and field.name != "requested_gain_modes"},
        system_timestamp=capture.timestamp,
        rx_theta_in_pis=config.rx_theta_in_pis,
        rx_spacing=config.rx_spacing,
        rx_lo=config.lo,
        rx_bandwidth=config.rf_bandwidth,
        avg_phase_diff=phase,
        requested_gain_modes=tuple(config.gain_control_modes),
    )
    snapshot_ns = monotonic_ns()
    return snapshot, dict(
        prepared_ns=prepared_ns, snapshot_ns=snapshot_ns,
        iq_sha256=runner.digest(matrix), complex64_bytes=matrix.nbytes,
        transport_iq_bytes=SAMPLES * 8, rssis=snapshot.rssis.tolist(), gains=snapshot.gains.tolist(),
        hardware_sample_time_valid=snapshot.sample_time_valid,
    )
