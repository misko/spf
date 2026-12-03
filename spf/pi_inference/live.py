"""Paired receive-only capture through ordinary Pluto USB IIO."""

import json
import re
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from threading import Barrier, BrokenBarrierError
from time import time

import numpy as np
import yaml

from spf.data_collector import DataSnapshotV7
from spf.sdrpluto.sdr_controller import PPlus, rx_config_from_receiver_yaml

from .sources import CapturedPair, validate_paired_config


SAMPLES_PER_CHANNEL = 524_288
_IIO_TIMEOUT_MS = 3_000
_CHANNEL_IDS = ["voltage0", "voltage1", "voltage2", "voltage3"]
_HEADING_MAX_AGE_S = 2.0
_USB_URI = re.compile(r"(?:pluto://)?(usb:\d+\.\d+\.\d+)")


@dataclass(frozen=True)
class Pose:
    heading_deg: float
    source: str
    gps_lat: float | None = None
    gps_long: float | None = None
    gps_timestamp: float | None = None

    def __post_init__(self):
        if not isfinite(self.heading_deg) or not 0 <= self.heading_deg < 360:
            raise ValueError("Heading must be in degrees clockwise from north, in [0, 360)")
        if not self.source:
            raise ValueError("Heading source is required")
        if self.gps_lat is not None and not -90 <= self.gps_lat <= 90:
            raise ValueError("GPS latitude is outside [-90, 90]")
        if self.gps_long is not None and not -180 <= self.gps_long <= 180:
            raise ValueError("GPS longitude is outside [-180, 180]")
        if self.gps_timestamp is not None and (
            not isfinite(self.gps_timestamp) or self.gps_timestamp < 0
        ):
            raise ValueError("GPS timestamp must be finite and nonnegative")


def fixed_heading(degrees: float) -> Callable[[], Pose]:
    """Use an explicitly supplied north-referenced orientation."""
    pose = Pose(degrees, "fixed")
    return lambda: pose


def file_heading(path: str | Path) -> Callable[[], Pose]:
    """Read a current north-referenced pose from an atomically published JSON file."""
    path = Path(path).expanduser()

    def read() -> Pose:
        try:
            values = json.loads(path.read_text())
            timestamp = float(values["timestamp"])
            age = time() - timestamp
            if not 0 <= age <= _HEADING_MAX_AGE_S:
                raise ValueError(
                    f"pose timestamp is in the future or older than {_HEADING_MAX_AGE_S:g} seconds"
                )
            gps = {
                key: float(values[key])
                for key in ("gps_lat", "gps_long", "gps_timestamp")
                if key in values
            }
            return Pose(float(values["heading_deg"]), "heading_file", **gps)
        except (KeyError, OSError, TypeError, ValueError) as error:
            raise ValueError(f"{path}: invalid live heading ({error})") from error

    return read


def load_radio_config(path: str | Path) -> dict:
    """Parse a receiver map with the current settings and known restore depth."""
    path = Path(path).expanduser()
    config = validate_paired_config(yaml.safe_load(path.read_text()), str(path))
    uris = set()
    serials = set()
    for index, receiver in enumerate(config["receivers"]):
        label = f"{path} receiver r{index}"
        uri = receiver.get("receiver-uri")
        serial = receiver.get("hardware-serial")
        match = _USB_URI.fullmatch(uri) if isinstance(uri, str) else None
        if match is None:
            raise ValueError(f"{label}: expected an ordinary USB IIO receiver-uri")
        if not isinstance(serial, str) or not serial.strip():
            raise ValueError(f"{label}: hardware-serial is required")
        if match[1] in uris or serial in serials:
            raise ValueError(f"{label}: receiver URI and hardware serial must be distinct")
        uris.add(match[1])
        serials.add(serial)
        if receiver.get("rx-transport", "iio") != "iio":
            raise ValueError(f"{label}: live inference requires ordinary USB IIO transport")
        if receiver["buffer-size"] != SAMPLES_PER_CHANNEL:
            raise ValueError(f"{label}: expected {SAMPLES_PER_CHANNEL} samples per channel")
        depth = receiver.get("rx-buffers")
        if type(depth) is not int or depth < 1:
            raise ValueError(f"{label}: rx-buffers must specify the known original kernel buffer count")
        for key in ("filter_fir_en", "rx-phase-inversion"):
            if key in receiver and receiver[key] not in (0, 1):
                raise ValueError(f"{label}: {key} must be 0 or 1")
        receiver["receiver-uri"] = f"pluto://{match[1]}"
        receiver["rx-transport"] = "iio"
        try:
            rx_config_from_receiver_yaml(receiver)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{label}: invalid receiver config ({error})") from error
    return config


class _IioReceiver:
    """Own one native one-block buffer and restore its original setup after use."""

    def __init__(self, raw, stack):
        import adi
        import iio

        from .iio_decoder import prepare_decoder

        self.uri = raw["receiver-uri"].removeprefix("pluto://")
        self.decoder = None
        self.prepare_decoder = prepare_decoder
        self.native_refill = iio._buffer_refill
        self.sdr = adi.ad9361(uri=self.uri)
        stack.callback(PPlus._destroy_iio_sdr, self.sdr)
        self.adc = self.sdr._rxadc
        context = self.sdr._ctx
        context.set_timeout(_IIO_TIMEOUT_MS)
        if context.attrs.get("hw_serial") != raw["hardware-serial"]:
            raise ValueError(f"{self.uri}: hardware serial does not match the radio config")
        firmware = context.attrs.get("fw_version")
        if raw.get("firmware-version", firmware) != firmware:
            raise ValueError(f"{self.uri}: firmware version does not match the radio config")
        self.scan_channels = tuple(
            sorted(
                (channel for channel in self.adc.channels if channel.scan_element),
                key=lambda channel: channel.index,
            )
        )
        if (
            [channel.id for channel in self.scan_channels] != _CHANNEL_IDS
            or self.sdr.rx_channel_names != _CHANNEL_IDS
        ):
            raise ValueError(f"{self.uri}: expected the Pluto dual-IQ scan channels")

        self._require_empty_queue()
        phy = self.sdr._ctrl
        control = [phy.find_channel(name) for name in _CHANNEL_IDS[:2]]
        lo = phy.find_channel("altvoltage0", is_output=True)
        if lo is None or any(channel is None for channel in control):
            raise ValueError(f"{self.uri}: expected both RX controls and RX LO")
        if lo.attrs["powerdown"].value != "0":
            raise ValueError(f"{self.uri}: RX LO is powered down")
        if "filter_fir_en" in raw:
            output = phy.find_channel("out")
            fir = output.attrs.get("voltage_filter_fir_en") if output is not None else None
            if fir is None or int(fir.value) != raw["filter_fir_en"]:
                raise ValueError(f"{self.uri}: filter_fir_en readback does not match the radio config")
        if "rx-phase-inversion" in raw:
            phase = phy.debug_attrs.get("adi,rx1-rx2-phase-inversion-enable")
            if phase is None or int(phase.value) != raw["rx-phase-inversion"]:
                raise ValueError(f"{self.uri}: RX phase inversion readback does not match the radio config")
        for key, readback in (
            ("f-carrier", [int(lo.attrs["frequency"].value)]),
            ("f-sampling", [int(ch.attrs["sampling_frequency"].value) for ch in control]),
            ("bandwidth", [int(ch.attrs["rf_bandwidth"].value) for ch in control]),
        ):
            if any(value != raw[key] for value in readback):
                raise ValueError(f"{self.uri}: {key} readback {readback} does not match {raw[key]}")
        modes = [channel.attrs["gain_control_mode"].value for channel in control]
        expected_modes = raw.get("rx-gain-modes", [raw.get("rx-gain-mode")] * 2)
        if modes != expected_modes:
            raise ValueError(f"{self.uri}: gain mode readback {modes} does not match {expected_modes}")
        gains = [float(channel.attrs["hardwaregain"].value.split()[0]) for channel in control]
        expected_gains = raw.get("rx-gains", [raw.get("rx-gain")] * 2)
        if any(
            mode == "manual" and gain != expected
            for mode, gain, expected in zip(modes, gains, expected_gains)
        ):
            raise ValueError(f"{self.uri}: manual hardware gain does not match the radio config")
        self.config = {**raw, "rx-gains": gains, "rx-gain-modes": modes}
        if firmware is not None:
            self.config["firmware-version"] = firmware

        initial_mask = tuple(channel.enabled for channel in self.scan_channels)
        self._set_buffer_count(1)
        stack.callback(self._set_buffer_count, raw["rx-buffers"])
        stack.callback(self._restore_mask, initial_mask)
        stack.callback(self._drop_buffer)
        self.sdr.rx_enabled_channels = [0, 1]
        self.sdr.rx_buffer_size = raw["buffer-size"]

    def _set_buffer_count(self, count):
        status = self.adc.set_kernel_buffers_count(count)
        if status not in (0, None):
            raise RuntimeError(f"{self.uri}: kernel buffer count {count} failed ({status})")

    def _drop_buffer(self):
        self.decoder = None
        self.sdr.rx_destroy_buffer()

    def _restore_mask(self, mask):
        for channel, enabled in zip(self.scan_channels, mask, strict=True):
            if channel.enabled != enabled:
                channel.enabled = enabled

    def _require_empty_queue(self):
        pending = int(self.adc.buffer_attrs["data_available"].value)
        if pending:
            raise RuntimeError(f"{self.uri}: {pending} IIO bytes pending, expected an empty RX queue")

    def _refill(self, gate):
        gate.wait()
        count = self.native_refill(self.sdr._rxbuf._buffer)
        expected = self.config["buffer-size"] * 8
        if count != expected:
            raise RuntimeError(f"{self.uri}: IIO refill returned {count} bytes, expected {expected}")
        return count

    def prime(self, gate):
        self.sdr._rx_init_channels()
        count = self._refill(gate)
        self.decoder = self.prepare_decoder(
            self.sdr._rxbuf, self.scan_channels, self.config["buffer-size"]
        )
        self._require_empty_queue()
        return count

    def capture(self, gate, pose):
        # The held block keeps the one-block device queue empty between
        # refills, including when the scheduler withholds an opportunity.
        self._require_empty_queue()
        count = self._refill(gate)
        matrix = self.decoder.decode(self.sdr._rxbuf, count)
        timestamp = time()
        rssi_gain = PPlus.get_rssi_and_gain(self)
        if not np.isfinite(rssi_gain).all() or any(
            np.ptp(channel.real) == 0 or np.ptp(channel.imag) == 0 for channel in matrix
        ):
            raise RuntimeError(f"{self.uri}: invalid RSSI, gain or constant IQ component")
        config = self.config
        snapshot = DataSnapshotV7(
            signal_matrix=matrix,
            system_timestamp=timestamp,
            rssis=rssi_gain[:2].copy(),
            gains=rssi_gain[2:].copy(),
            rx_theta_in_pis=config["theta-in-pis"],
            rx_spacing=config["antenna-spacing-m"],
            rx_lo=config["f-carrier"],
            rx_bandwidth=config["bandwidth"],
            avg_phase_diff=None,
            rx_heading_in_pis=pose.heading_deg / 180.0,
            gps_lat=pose.gps_lat,
            gps_long=pose.gps_long,
            gps_timestamp=pose.gps_timestamp,
            requested_gain_modes=tuple(config["rx-gain-modes"]),
        )
        snapshot.heading = pose.heading_deg
        return snapshot


def _paired_call(pool, receivers, method, *args):
    gate = Barrier(2, timeout=_IIO_TIMEOUT_MS / 1_000 + 1)

    def call(receiver):
        try:
            return getattr(receiver, method)(gate, *args)
        except BaseException:
            gate.abort()
            raise

    first, second = (pool.submit(call, receiver) for receiver in receivers)
    wait((first, second))
    # Report a native failure in preference to its peer's aborted barrier.
    for future in (first, second):
        error = future.exception()
        if error is not None and not isinstance(error, BrokenBarrierError):
            raise error
    return first.result(), second.result()


class LiveSource:
    def __init__(self, config, receivers, heading_provider, pool):
        self.config = {**config, "receivers": [receiver.config for receiver in receivers]}
        self.receivers = receivers
        self.heading_provider = heading_provider
        self.pool = pool

    def capture(self, index: int) -> CapturedPair:
        pose = self.heading_provider()
        snapshots = _paired_call(self.pool, self.receivers, "capture", pose)
        return CapturedPair(index, snapshots, pose.source)


@contextmanager
def live_source(
    radio_config: dict,
    heading_provider: Callable[[], Pose],
    *,
    receiver_factory=None,
) -> Iterator[LiveSource]:
    """Open paired radios, discard the priming refill and wait for admitted ticks."""
    heading_provider()
    if receiver_factory is None:
        from .iio_decoder import warm_decoder

        warm_decoder()
        receiver_factory = _IioReceiver

    with ExitStack() as stack:
        receivers = tuple(receiver_factory(raw, stack) for raw in radio_config["receivers"])
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2, thread_name_prefix="pi-radio"))
        _paired_call(pool, receivers, "prime")
        yield LiveSource(radio_config, receivers, heading_provider, pool)
