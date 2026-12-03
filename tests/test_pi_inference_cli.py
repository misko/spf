import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numba
import numpy as np
import torch
import yaml

from spf.dataset.spf_dataset import training_only_keys, v5inferencedataset
from spf.dataset.spf_nn_dataset_wrapper import v5spfdataset_nn_wrapper
from spf.dataset.v7_data import v7rx_new_dataset
from spf.filters.particle_dual_radio_nn_filter import PFSingleThetaDualRadioNN
from spf.scripts.train_single_point import load_model
from spf.scripts.train_utils import load_defaults
from spf.scripts.zarr_utils import zarr_open_from_lmdb_store_cm, zarr_shrink


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = 524_288
FRAMES = 9
FIRST_TIMESTAMP = 1_780_000_000


def write_capture(archive, capture_yaml):
    receivers = [
        {
            "receiver-uri": f"pluto://usb:1.{index + 2}.5",
            "theta-in-pis": index * 0.5,
            "antenna-spacing-m": 0.043,
            "nelements": 2,
            "buffer-size": SAMPLES,
            "rx-buffers": 4,
            "rx-gain-mode": "manual",
            "rx-gain": 30,
            "f-carrier": 5_840_000_000,
            "f-sampling": 30_000_000,
            "f-intermediate": 0,
            "bandwidth": 3_000_000,
        }
        for index in range(2)
    ]
    config = {"data-version": 7, "receivers": receivers}
    capture_yaml.write_text(yaml.safe_dump(config))
    # Store one more pair than the CLI requests, so the frame limit crosses
    # the eight-pair warmup and stops before the end of the archive.
    count = FRAMES + 1
    capture = v7rx_new_dataset(str(archive), count, SAMPLES, 2, config)
    try:
        phase = np.arange(128) * (2 * np.pi / 128)
        carrier = np.exp(1j * phase)
        pilot = 12 * np.exp(3j * phase)
        for receiver, radio in enumerate(receivers):
            group = capture[f"receivers/r{receiver}"]
            group["system_timestamp"][:] = (
                FIRST_TIMESTAMP + np.arange(count) / 4 + receiver / 128
            )
            group["heading"][:] = 33 + 4 * np.arange(count) + receiver
            group["rx_theta_in_pis"][:] = radio["theta-in-pis"]
            group["rx_spacing"][:] = radio["antenna-spacing-m"]
            group["rx_lo"][:] = radio["f-carrier"]
            group["rx_bandwidth"][:] = radio["bandwidth"]
            group["gains"][:] = np.full((count, 2), 29.0 + receiver)
            for frame in range(count):
                tone = (100 + 20 * receiver + 5 * frame) * carrier
                antenna_phase = np.exp(1j * (0.25 + 0.4 * receiver + 0.1 * frame))
                waveform = np.stack((tone + pilot, tone * antenna_phase - pilot)).astype(np.complex64)
                group["signal_matrix"][frame] = np.tile(waveform, (1, SAMPLES // 128))
    finally:
        capture.store.close()
    zarr_shrink(str(archive))


def write_checkpoint(model_yaml, checkpoint):
    config = yaml.safe_load((ROOT / "tests/model_configs/test_paired_net.yaml").read_text())
    config["global"].update(
        nthetas=65, phase_input=False, rx_spacing_input=True, windowed_beamformer_input=True
    )
    config["model"]["load_single"] = False
    config["model"]["single"]["output_ntheta"] = 65
    config["model"]["single"]["windows_stats_net"] = {
        "windowed_beamformer": True,
        "hidden_channels": 4,
        "outputs": 4,
    }
    config["datasets"] = {"snapshots_adjacent_stride": 1}
    model_yaml.write_text(yaml.safe_dump(config))
    config = load_defaults(config)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = load_model(config["model"], config["global"])
    torch.save({"model_state_dict": model.state_dict(), "epoch": 0, "step": 0}, checkpoint)


def reference_replay(archive, capture_yaml, model_yaml, checkpoint):
    rendered = v5inferencedataset(
        str(capture_yaml),
        nthetas=65,
        paired=True,
        vehicle_type="rover",
        skip_fields=["signal_matrix", *training_only_keys],
        skip_segmentation=True,
    )
    iq_digests = []
    model_heads = []

    def record_heads(_module, _inputs, outputs):
        heads = {}
        for name, output in outputs.items():
            array = output.detach().numpy()
            heads[name] = [array.dtype.str, list(array.shape), sha256(array.tobytes()).hexdigest()]
        model_heads.append(heads)

    # Read the stored rows directly and publish them through the capture dataset API.
    render_fields = (
        "system_timestamp", "rx_theta_in_pis", "rx_spacing", "rx_lo", "rx_bandwidth", "gains",
    )
    try:
        with zarr_open_from_lmdb_store_cm(str(archive)) as data:
            radios = [data[f"receivers/r{receiver}"] for receiver in range(2)]
            for frame in range(FRAMES):
                iq_digests.append([])
                for receiver, group in enumerate(radios):
                    iq = group["signal_matrix"][frame]
                    iq_digests[-1].append(sha256(iq.tobytes()).hexdigest())
                    raw = {key: group[key][frame] for key in render_fields}
                    raw["rx_heading_in_pis"] = group["heading"][frame] / 180
                    raw["signal_matrix"] = iq[None, None]
                    rendered.write_to_idx(frame, receiver, raw)

        wrapper = v5spfdataset_nn_wrapper(
            rendered, str(model_yaml), str(checkpoint), None, absolute=True
        )
        with wrapper.model.register_forward_hook(record_heads):
            trajectory = PFSingleThetaDualRadioNN(wrapper).trajectory(
                mean=torch.tensor([[0.0, 0.0]]),
                std=torch.tensor([[20.0, 0.1]]),
                noise_std=torch.tensor([[0.075, 0.001]]),
                N=32_768,
                seed=0,
                steps=FRAMES,
            )
    finally:
        rendered.close()
        rendered.incoming_queue.close()
    return trajectory, model_heads, iq_digests


def test_replay_cli_matches_capture_renderer_model_and_filter(tmp_path):
    archive = tmp_path / "capture.zarr"
    capture_yaml = tmp_path / "geometry.yaml"
    model_yaml = tmp_path / "model.yaml"
    checkpoint = tmp_path / "weights.pth"
    write_capture(archive, capture_yaml)
    write_checkpoint(model_yaml, checkpoint)

    result = subprocess.run(
        [
            sys.executable, "-m", "spf.pi_inference", "replay", "--archive", str(archive),
            "--model-config", str(model_yaml), "--checkpoint", str(checkpoint),
            "--frames", str(FRAMES), "--audit",
        ],
        cwd=ROOT,
        env={**os.environ, "MPLBACKEND": "Agg", "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(rows) == FRAMES

    torch_threads = torch.get_num_threads()
    numba_threads = numba.get_num_threads()
    try:
        torch.set_num_threads(4)
        numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))
        trajectory, model_heads, iq_digests = reference_replay(
            archive, capture_yaml, model_yaml, checkpoint
        )
    finally:
        numba.set_num_threads(numba_threads)
        torch.set_num_threads(torch_threads)

    assert iq_digests[0][0] != iq_digests[0][1]
    assert model_heads[0]["paired"] != model_heads[-1]["paired"]
    results = zip(rows, trajectory, model_heads, iq_digests, strict=True)
    for frame, (row, estimate, heads, digests) in enumerate(results):
        assert row["frame"] == row["pair_index"] == frame
        assert row["warmup"] is (frame < 8)
        assert row["heading_source"] == "archive"
        assert len(row["source"]) == 2
        for receiver, (source, digest) in enumerate(zip(row["source"], digests, strict=True)):
            assert source["index"] == frame
            assert source["sha256"] == digest
            assert source["heading_deg"] == 33 + 4 * frame + receiver
            assert source["rx_theta_in_pis"] == receiver * 0.5
            assert source["system_timestamp"] == FIRST_TIMESTAMP + frame / 4 + receiver / 128
            assert source["system_timestamp_valid"] is True
        assert row["heads"] == heads
        assert row["mean"] == estimate["mu"].tolist()
        assert row["variance"] == estimate["var"].tolist()
