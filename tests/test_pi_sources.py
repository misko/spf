import json
from time import time

import numpy as np
import pytest
import yaml

from spf.dataset.v4_data import v4rx_new_dataset
from spf.pi_inference.live import (
    file_heading,
    fixed_heading,
    live_source,
    load_radio_config,
)
from spf.pi_inference.sources import replay_pairs


def receiver(index, samples=16):
    return {
        "f-carrier": 2_400_000_000,
        "bandwidth": 18_000_000,
        "f-sampling": 30_720_000,
        "f-intermediate": 0,
        "nelements": 2,
        "buffer-size": samples,
        "receiver-uri": f"pluto://usb:1.{index + 2}.5",
        "rx-buffers": 4,
        "rx-gain": 50,
        "rx-gain-mode": "manual",
        "theta-in-pis": index * 0.5,
        "antenna-spacing-m": 0.043,
        "hardware-serial": f"receiver-{index}",
    }


def make_capture(path, *, gap=False):
    receivers = [receiver(0), receiver(1)]
    config = {"receivers": receivers}
    capture = v4rx_new_dataset(str(path), 7, 16, 2, config)
    try:
        for index, raw in enumerate(receivers):
            z = capture[f"receivers/r{index}"]
            rows = 6 - index
            times = [100.0, 0.0, 100.0, np.nan, 110.0, 120.0]
            z["system_timestamp"][:rows] = times[:rows]
            z["heading"][:rows] = np.arange(rows) + 30 * (index + 1)
            z["gps_lat"][:rows] = 37.5
            z["gps_long"][:rows] = -122.3
            z["gps_timestamp"][:rows] = [20.0, 0.0, 19.0, np.nan, 25.0, 26.0][:rows]
            z["rx_theta_in_pis"][:rows] = raw["theta-in-pis"]
            z["rx_spacing"][:rows] = raw["antenna-spacing-m"]
            z["rx_lo"][:rows] = raw["f-carrier"]
            z["rx_bandwidth"][:rows] = raw["bandwidth"]
            z["rssis"][:rows] = np.full((rows, 2), -30.5 - index)
            z["gains"][:rows] = np.full((rows, 2), 60.5 + index)
            z["signal_matrix"][:rows] = np.full((rows, 2, 16), index * (2 + 3j))
        if gap:
            capture["receivers/r0/rx_bandwidth"][2] = 0
    finally:
        capture.store.close()
    return config


def test_replay_preserves_written_rows_with_unknown_clocks(tmp_path):
    archive = tmp_path / "capture.zarr.tmp"
    expected_config = make_capture(archive)
    with replay_pairs(archive) as source:
        assert source.config == expected_config
        assert source.frame_count == 5
        pairs = list(source)
    assert [pair.source_indices for pair in pairs] == [(row, row) for row in range(5)]
    assert [pair.timestamps_valid for pair in pairs] == [
        (True, True), (False, False), (False, False), (False, False), (True, True),
    ]
    assert pairs[1].heading_source == "archive"
    first, second = pairs[1].snapshots
    assert first.signal_matrix.flags.owndata and not first.signal_matrix.any()
    np.testing.assert_array_equal(second.signal_matrix, np.full((2, 16), 2 + 3j))
    assert first.heading == 31.0
    assert second.rx_heading_in_pis == 61.0 / 180.0
    assert first.system_timestamp == 0.0
    assert pairs[2].snapshots[0].system_timestamp == 100.0
    assert np.isnan(pairs[3].snapshots[1].system_timestamp)
    assert np.isnan(pairs[3].snapshots[1].gps_timestamp)
    assert first.avg_phase_diff is None
    assert second.iq_power_dbfs is None


def test_replay_rejects_geometry_override_and_an_interior_unwritten_row(tmp_path):
    archive = tmp_path / "capture.zarr"
    config = make_capture(archive)
    config["receivers"][0]["theta-in-pis"] = 0.5
    override = tmp_path / "wrong.yaml"
    override.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="archived rx_theta_in_pis disagrees"):
        with replay_pairs(archive, override):
            pytest.fail("wrong capture geometry was accepted")
    incomplete = tmp_path / "gap.zarr"
    make_capture(incomplete, gap=True)
    with pytest.raises(ValueError, match="populated rows follow an unwritten row"):
        with replay_pairs(incomplete):
            pytest.fail("interior unwritten row was accepted")


def test_live_pose_sources_reject_default_and_stale_heading(tmp_path):
    assert fixed_heading(0)().heading_deg == 0
    with pytest.raises(ValueError, match="degrees clockwise"):
        fixed_heading(float("nan"))
    path = tmp_path / "heading.json"
    read = file_heading(path)
    path.write_text(json.dumps({"heading_deg": 82, "timestamp": time() - 4}))
    with pytest.raises(ValueError, match="older than"):
        read()
    path.write_text(json.dumps({"heading_deg": 94, "timestamp": time(), "gps_lat": 42}))
    pose = read()
    assert pose.source == "heading_file"
    assert pose.heading_deg == 94
    assert pose.gps_lat == 42
    assert pose.gps_long is None


def test_live_source_primes_without_substituting_heading_or_receiver_order(tmp_path):
    path = tmp_path / "radios.yaml"
    path.write_text(yaml.safe_dump({"receivers": [receiver(i, 524_288) for i in range(2)]}))
    config = load_radio_config(path)
    calls = []

    class TestReceiver:
        def __init__(self, raw, stack):
            self.config = raw
            self.identity = raw["hardware-serial"]
            stack.callback(calls.append, ("close", self.identity))

        def prime(self, gate):
            gate.wait()
            calls.append(("prime", self.identity))

        def capture(self, gate, pose):
            gate.wait()
            return self.identity, pose.heading_deg

    with live_source(config, fixed_heading(47), receiver_factory=TestReceiver) as source:
        pair = source.capture(3)
        assert pair.index == 3
        assert pair.heading_source == "fixed"
        assert pair.snapshots == (("receiver-0", 47), ("receiver-1", 47))
    assert set(calls[:2]) == {("prime", "receiver-0"), ("prime", "receiver-1")}
    assert calls[2:] == [("close", "receiver-1"), ("close", "receiver-0")]
