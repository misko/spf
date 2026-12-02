# Pi 5 admission benchmark

The scheduler offered four dual-radio capture opportunities per second. It accepted two pairs per second in both recording modes. All 640 scored estimates missed the 250 ms and 500 ms deadlines. [Results](report.md) · [CPU and USB profile with 4 Hz capacity plan](../pi_4hz_capacity/report.md) · [Protocol](protocol.md) · [Source review](review/source.md)

## Check the published evidence

From the repository root, use Python 3.11 or newer with PyYAML installed. The scheduler tests use the standard library. The evidence commands print recomputed results as JSON.

```sh
python3 -B -m unittest discover -s benchmarks/pi_admission_4hz/tests -v
python3 -B benchmarks/pi_admission_4hz/review/verify_admission.py
python3 -B benchmarks/pi_admission_4hz/review/verify_usb.py
```

The admission check follows the opportunity and capture events, verifies frame timing and archived IQ hashes, and compares saved outputs from the same-IQ replays. The USB check counts observed data bytes and checks that scored bulk input belongs to admitted receiver calls. Both use the saved run evidence. The public admission check also verifies the runner and published evidence manifests. [Trial order](results/trial_order.tsv) · [Published evidence hashes](raw/published_evidence.sha256) · [Runner hashes](raw/runner.sha256)

Use the project environment to run the DSP, phase, and IQ publication tests.

```sh
python3 -m pytest tests/test_dsp_promotion.py tests/test_preprocessing_fast_path.py tests/test_phase_nogil.py tests/test_live_iq_publication.py
```

The original verifier outputs record the Pi fingerprint checks and the USB observer qualification. The local preservation result records the workspace check. To rerun the Pi fingerprint and `strace` comparisons, pass `--full-evidence --job /path/to/original/job` to the two evidence scripts. The local workspace check requires its original snapshot and pre-publication Git index. The original job holds the sample archives, private host inventories, process logs, and observer qualification traces. [Original admission verification](review/admission_verification.json) · [Original USB verification](review/usb_verification.json) · [Local workspace check](verification/local_after.json)

## Prerequisites for a live run

The historical runner used four Pi 5 cores at nice +19, the Pi's SPF Python environment, and two dual-RX Pluto+ devices on ordinary PyADI and libiio 0.24. The runner pins the serials and firmware. Run the probes from a fresh job directory with `raw` and `results` subdirectories. The radio discovery probe maps the pinned serials to the current USB addresses. [Launcher](probes/run_case.sh) · [Radio discovery](probes/discover_radios.py)

The wrapper expects the sibling `2026_11_28_fp32_paired_100k` bundle with `input/capture.yaml`, `model/config.yml`, `model/checkpoint_e1_s100000.pth`, and `reference/native.json`. The sibling `2026_11_29_dsp_promotion/promoted` must contain the qualified SPF source. The probe checks the loaded module location and the pinned input and renderer hashes. The replay command also requires the qualification's `baseline` tree, the recording-on USB audit's `iq.zarr`, and the frozen replay runner in the sibling `2026_11_29_no_record/runner`. [Input hashes](results/trial_01_on/summary.json) · [Frozen replay runner](../pi_no_record/runner) · [Replay adapter](probes/replay_audit.py)

For a USB byte audit, build `probes/usb_bytes.so` on the Pi in the job directory. The launcher preloads the observer for the byte audits.

```sh
cc -O2 -fPIC -shared -o probes/usb_bytes.so probes/usb_bytes.c -ldl -pthread
```

The repository includes the qualified renderer and the support changes used by the live pipeline. The published data contains no checkpoint or raw IQ. The published evidence checks run without the Pi or its frozen bundle.
