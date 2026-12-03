# Complete RO3 replay on Kalman

**The stock and optimized paths matched byte for byte on all 684 pairs.** All 147 resampling events selected the same particles in the same order. The optimized path ran the Numba detrend for all 1,368 receiver inputs and matched through 10 allocator trims. [Comparison and arm metadata](comparison.json)

The offline comparison streams the 684 ordered pairs in the August 7 01:27:43 RO3 manifest through two fresh x86-64 CPU processes at nice +19. Each receiver contributes two 524,288-sample `complex64` channels per pair. Both arms start from archived IQ with the original pose, timestamps, aggregate gain and RSSI, and capture geometry. Receiver orientations are `0` and `0.5` in units of π. The replay uses the historical manifest only for source row, timestamp, and IQ SHA-256 verification.

The stock arm runs the pre-promotion detrending and beamforming modules, the stock snapshot preparation, and the stock V7 collector with recording disabled. Its Python GC runs normally. The optimized arm runs owned-IQ inference preparation, the owned-IQ collector, and the promoted DSP. It collects generation 2 and freezes the heap after the first eight estimates, trims glibc after every 64 subsequent estimates, and unfreezes after replay. Both arms use the same thread queue, frozen FP32 100k paired checkpoint, absolute-north wrapper, and 32,768-particle causal PF at seed 0 with its existing per-observation time step.

The trace covers source identity, detrended IQ, raw window beam outputs and statistics, shared rendered inputs, the collated model input, both neural heads, north likelihoods, the full PF particles and weights, ordered resampling indices, and PF mean and variance. SHA-256 comparisons include numeric dtype and shape. The optimized snapshot omits the archive statistics `avg_phase_diff` and `iq_power_dbfs`. The trace also checks renderer IQ ownership and verifies that the queue carries rendered features without raw IQ.

This test starts at decoded IQ and processes pairs serially as fast as they can be read. It checks output parity on x86-64. The live trials cover radio reads, admission, handoff, and real-time pacing. The separately paced Pi replay checks output parity on the deployment platform. The wall time in the arm metadata includes tracing and archive I/O.

## Verify and reproduce

Recompute the published comparison from both compressed traces using only Python's standard library. Verification leaves the artifacts untouched.

```sh
nice -n 19 python3 -B benchmarks/pi_gc_freeze_4hz/full_replay/replay.py \
  --compare-only --out benchmarks/pi_gc_freeze_4hz/full_replay
```

For a fresh inference replay, supply the read-only RO3 V7 LMDB, capture YAML, full native manifest, and the original FP32 100k model directory. The output directory must be new. The harness checks the model and DSP fingerprints and reads the archive without copying it.

```sh
ro3_source=/path/to/raw/rover_2026_08_07_01_27_43_nRX2_bounce_spacing0p043_tag_RO3
ro3_model=/path/to/fp32_100k/model
ro3_manifest=/path/to/capture_native/full/rover_20260807_012743_c94d6e7c.npz
ro3_output=$(mktemp -d)
nice -n 19 .venv/bin/python -B benchmarks/pi_gc_freeze_4hz/full_replay/replay.py \
  --archive "$ro3_source.zarr.tmp" --capture-yaml "$ro3_source.yaml.tmp" \
  --manifest "$ro3_manifest" --model "$ro3_model" --out "$ro3_output/replay"
```
