"""Read paired rover IQ in its original receiver and row order."""

from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path

import numpy as np
import yaml
import zarr

from spf.data_collector import DataSnapshotV7
from spf.direct_radio.gain_control import GAIN_MODE_CODES


@dataclass(frozen=True)
class CapturedPair:
    index: int
    snapshots: tuple[DataSnapshotV7, DataSnapshotV7]
    heading_source: str
    source_indices: tuple[int, int] | None = None
    scheduled_monotonic_ns: int | None = None
    ready_monotonic_ns: int | None = None
    timestamps_valid: tuple[bool, bool] | None = None


GEOMETRY = {
    "rx_theta_in_pis": "theta-in-pis",
    "rx_spacing": "antenna-spacing-m",
    "rx_lo": "f-carrier",
    "rx_bandwidth": "bandwidth",
}
_RADIO_INTEGER_FIELDS = ("f-carrier", "bandwidth", "f-sampling", "f-intermediate")
_PAIRED_FIELDS = ("antenna-spacing-m", "f-carrier", "bandwidth", "buffer-size")
_SOURCE_SCALARS = (
    "system_timestamp", "heading", "gps_lat", "gps_long", "gps_timestamp", *GEOMETRY,
)
_SOURCE_ARRAYS = ("rssis", "gains")
_OMITTED = {"signal_matrix", "avg_phase_diff", "iq_power_dbfs", "rx_heading_in_pis"}
_GAIN_MODE_NAMES = {code: name for name, code in GAIN_MODE_CODES.items()}
_GAIN_MODE_FIELDS = ("requested_gain_mode_rx1", "requested_gain_mode_rx2")
_SERIES = {
    "gain_observation_count": {
        "gain_observation_sample_bounds": (2,),
        "gain_observation_index": (2,),
        "gain_observation_db": (2,),
        "gain_observation_valid": (),
        "gain_observation_read_duration_ns": (),
    },
    "gain_event_count": {"gain_event_sample_sequence": (), "gain_event_flags": ()},
}


def validate_paired_config(config: object, label: str) -> dict:
    """Validate the geometry contract of the existing paired renderer."""
    if not isinstance(config, dict):
        raise ValueError(f"{label}: expected a capture YAML mapping")
    receivers = config.get("receivers")
    if not isinstance(receivers, list) or len(receivers) != 2:
        raise ValueError(f"{label}: expected exactly two receiver configurations")
    normalized = []
    for index, raw in enumerate(receivers):
        if not isinstance(raw, dict):
            raise ValueError(f"{label}: receiver r{index} must be a mapping")
        receiver = dict(raw)
        try:
            # Legacy capture YAML writes some frequencies in scientific notation.
            for key in _RADIO_INTEGER_FIELDS:
                numeric = float(receiver[key])
                if not numeric.is_integer() or (key != "f-intermediate" and numeric <= 0):
                    raise ValueError(key)
                receiver[key] = int(numeric)
            for key in ("theta-in-pis", "antenna-spacing-m"):
                receiver[key] = float(receiver[key])
                if not isfinite(receiver[key]):
                    raise ValueError(key)
            if receiver["antenna-spacing-m"] <= 0.001:
                raise ValueError("antenna-spacing-m")
            if receiver["nelements"] != 2:
                raise ValueError("nelements (expected 2)")
            if type(receiver["buffer-size"]) is not int or receiver["buffer-size"] <= 0:
                raise ValueError("buffer-size")
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{label}: invalid receiver r{index} geometry ({error})") from error
        normalized.append(receiver)

    for key in _PAIRED_FIELDS:
        if normalized[0][key] != normalized[1][key]:
            raise ValueError(f"{label}: paired receivers differ in {key}")
    return {**config, "receivers": normalized}


class _RecordedReceiver:
    def __init__(self, group, config, label):
        self.label = label
        self.geometry = {column: config[key] for column, key in GEOMETRY.items()}
        self.iq = group.get("signal_matrix")
        if (
            not isinstance(self.iq, zarr.Array)
            or self.iq.ndim != 3
            or self.iq.shape[1:] != (2, config["buffer-size"])
            or self.iq.dtype != np.dtype(np.complex64)
        ):
            raise ValueError(f"{label}: expected complex64 IQ shaped (rows, 2, buffer-size)")
        capacity = self.iq.shape[0]
        keys = set(group.array_keys())

        def column(key, shape):
            value = group.get(key)
            if (
                not isinstance(value, zarr.Array)
                or value.shape != (capacity, *shape)
                or value.dtype.kind not in ("f", "i", "u")
            ):
                raise ValueError(f"{label}: missing or invalid {key} column")
            return value[:]

        self.metadata = {key: column(key, ()) for key in _SOURCE_SCALARS}
        self.metadata.update({key: column(key, (2,)) for key in _SOURCE_ARRAYS})
        # The archive writes IQ before geometry. These fields are nonzero for
        # every written receiver and zero in the preallocated unwritten tail.
        # The host clock alone cannot identify written rows in older captures.
        populated = np.logical_and.reduce([
            self.metadata[key] != 0 for key in ("rx_spacing", "rx_lo", "rx_bandwidth")
        ])
        self.frame_count = int(np.count_nonzero(populated))
        if not populated[: self.frame_count].all():
            raise ValueError(f"{label}: populated rows follow an unwritten row")
        timestamps = self.metadata["system_timestamp"][: self.frame_count]
        known = np.where(np.isfinite(timestamps) & (timestamps > 0), timestamps, 0)
        self.timestamps_valid = known > np.maximum.accumulate(np.r_[0, known])[:-1]
        for key in ("heading", *_SOURCE_ARRAYS):
            if not np.isfinite(self.metadata[key][: self.frame_count]).all():
                raise ValueError(f"{label}: nonfinite {key} in populated rows")
        for key, expected in self.geometry.items():
            if np.any(self.metadata[key][: self.frame_count] != expected):
                raise ValueError(f"{label}: archived {key} disagrees with capture geometry")

        ignored = _OMITTED | self.metadata.keys() | {
            key for columns in _SERIES.values() for key in columns
        }
        for field in fields(DataSnapshotV7):
            key = field.name
            if key in keys and key not in ignored:
                value = group[key]
                if value.shape not in ((capacity,), (capacity, 2)):
                    raise ValueError(f"{label}: invalid {key} column")
                self.metadata[key] = value[:]

        self.modes = {key: column(key, ()) for key in _GAIN_MODE_FIELDS if key in keys}
        self.series = {}
        for count_key, series in _SERIES.items():
            if not (keys & (set(series) | {count_key})):
                continue
            count = column(count_key, ())
            if count.dtype.kind not in ("u", "i"):
                raise ValueError(f"{label}: {count_key} must contain integers")
            capacity_per_row = group.get(next(iter(series)))
            if not isinstance(capacity_per_row, zarr.Array) or capacity_per_row.ndim < 2:
                raise ValueError(f"{label}: missing {next(iter(series))} column")
            width = capacity_per_row.shape[1]
            written_counts = count[: self.frame_count]
            if np.any((written_counts < 0) | (written_counts > width)):
                raise ValueError(f"{label}: {count_key} exceeds stored capacity")
            for key, shape in series.items():
                values = group.get(key)
                if not isinstance(values, zarr.Array) or values.shape != (capacity, width, *shape):
                    raise ValueError(f"{label}: missing or invalid {key} column")
                self.series[key] = values, count

    def snapshot(self, index):
        # Zarr decodes one row into an independent array. Keep ownership through
        # the renderer, including with stores that return a view.
        matrix = np.require(self.iq[index], requirements=("C", "O", "A"))
        if not np.isfinite(matrix).all():
            raise ValueError(f"{self.label}: nonfinite IQ at row {index}")
        values = {key: column[index] for key, column in self.metadata.items()}
        for key, (column, count) in self.series.items():
            values[key] = column[index, : int(count[index])]
        values.setdefault("gain_observation_valid", np.empty(0, dtype=np.bool_))
        values.setdefault("gain_event_flags", np.empty(0, dtype=np.uint16))
        if self.modes:
            values["requested_gain_modes"] = tuple(
                _GAIN_MODE_NAMES.get(int(self.modes[key][index]), "") if key in self.modes else ""
                for key in _GAIN_MODE_FIELDS
            )
        heading = float(values.pop("heading"))
        for key in _SOURCE_SCALARS:
            if key != "heading":
                values[key] = float(values[key])
        snapshot = DataSnapshotV7(
            signal_matrix=matrix, avg_phase_diff=None, rx_heading_in_pis=heading / 180.0, **values
        )
        snapshot.heading = heading
        return snapshot


class ReplaySource:
    def __init__(self, config: dict, radios: tuple[_RecordedReceiver, _RecordedReceiver]):
        self.config = config
        self.radios = radios
        # Interrupted recordings can leave one receiver ahead of the other.
        self.frame_count = min(radio.frame_count for radio in radios)
        if not self.frame_count:
            raise ValueError("Archive contains no complete paired rows")

    def __iter__(self) -> Iterator[CapturedPair]:
        first, second = self.radios
        for index in range(self.frame_count):
            yield CapturedPair(
                index=index,
                snapshots=(first.snapshot(index), second.snapshot(index)),
                heading_source="archive",
                source_indices=(index, index),
                timestamps_valid=(
                    bool(first.timestamps_valid[index]),
                    bool(second.timestamps_valid[index]),
                ),
            )


def _capture_config(root, archive: Path, capture_config: str | Path | None) -> dict:
    if capture_config is not None:
        document = Path(capture_config).expanduser().read_text()
    elif "config" in root and root["config"].shape == (1,) and root["config"][0]:
        document = root["config"][0]
    else:
        name = archive.name.replace(".zarr", ".yaml", 1)
        sibling = archive.with_name(name)
        if sibling == archive or not sibling.is_file():
            raise ValueError(f"{archive}: missing capture YAML")
        document = sibling.read_text()
    return validate_paired_config(yaml.safe_load(document), str(archive))


@contextmanager
def replay_pairs(
    archive: str | Path, capture_config: str | Path | None = None
) -> Iterator[ReplaySource]:
    """Open a read-only SPF LMDB and stream its complete paired prefix."""
    path = Path(archive).expanduser()
    if not (path / "data.mdb").is_file():
        raise ValueError(f"{path}: expected an SPF Zarr LMDB directory")
    # Reuse the capture store layout and read-only flags without allocating a
    # writable environment or requiring an LMDB lock file.
    with closing(zarr.LMDBStore(str(path), readonly=True, lock=False)) as store:
        root = zarr.open_group(store, mode="r")
        config = _capture_config(root, path, capture_config)
        receivers = root.get("receivers")
        if not isinstance(receivers, zarr.Group) or set(receivers.group_keys()) != {"r0", "r1"}:
            raise ValueError(f"{path}: expected archive receiver groups r0 and r1")
        first, second = config["receivers"]
        yield ReplaySource(
            config,
            (
                _RecordedReceiver(receivers["r0"], first, f"{path} r0"),
                _RecordedReceiver(receivers["r1"], second, f"{path} r1"),
            ),
        )
