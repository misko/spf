# Run paired bearing inference on a Raspberry Pi 5

`python -m spf.pi_inference` streams absolute-north bearing estimates from a V7 ROVER IQ recording or from two dual-RX Pluto+ receivers. Both sources use the same CPU renderer, paired network, and causal particle filter. The command writes one JSON object per processed pair. It runs independently of the rover collection and navigation processes.

## Replay a recording

Use the Python environment that contains SPF, CPU PyTorch, Numba and the V7 Zarr/LMDB dependencies. Run from this checkout or install this revision into that environment. Supply the paired model’s YAML and checkpoint together. The verified model is the FP32 step-100,000 paired checkpoint with SHA-256 `8cc9e0e398ee3cc1f01202e27888ba0ef8be684ac8d079e94983186d99c31564`.

```sh
nice -n 19 python -m spf.pi_inference replay \
  --archive "$recording" --capture-config "$capture_yaml" \
  --model-config "$model_yaml" --checkpoint "$weights" \
  --output ro3-bearings.jsonl
```

`recording` is the Zarr LMDB directory containing `data.mdb`. The input retains its original receiver order, headings, spacing and antenna mounts. Omit `--capture-config` to read an embedded configuration or the adjacent capture YAML. `--frames 80` stops after the first 80 pairs. Omitting it replays the complete paired recording. For regression checks, add `--audit` to include tensor and input digests. Use a new output filename, or omit `--output` to stream JSON Lines to stdout.

## Run live on the Pi

Give the command exclusive access to both receivers. Stop any collector using those devices first. Use a capture YAML that describes the receivers in their intended order. Each receiver needs its current USB `receiver-uri`, `hardware-serial`, original `rx-buffers` depth, and its actual geometry, sample rate, bandwidth, gain mode and LO frequency. The qualified profile uses ordinary USB IIO and 524,288 samples per channel. The command checks device identity and receive settings before capture. It temporarily selects the two RX channels and uses one kernel buffer per device. On exit it restores the channel mask and configured buffer depth. The measured Pi setup used an original depth of four. [Qualified configuration layout](../benchmarks/pi_admission_4hz/results/preflight/live_capture.yaml)

```sh
nice -n 19 python -m spf.pi_inference live \
  --radio-config "$radio_yaml" --heading-file "$pose_json" \
  --model-config "$model_yaml" --checkpoint "$weights" \
  --output live-bearings.jsonl
```

Supply heading clockwise from north in degrees. The pose producer should atomically replace the JSON file with a current Unix `timestamp` in seconds and a `heading_deg` value. The command accepts a pose up to two seconds old. Optional fields are `gps_lat`, `gps_long`, and `gps_timestamp`. A stationary bench can use `--heading-deg` with its known orientation. Check the mount angles and receive phase convention on the vehicle carrying the antennas. The raw capture and training batch used different receiver-0 mounts on the August 7 RO3 session. [Geometry and accuracy comparison](../reports/2026_12_03_pi_4hz_gc_freeze.md)

Live mode offers a capture every 250 ms. It reserves room for a pair before reading IQ. When both slots are occupied it skips that opportunity. After warmup, a completed capture that waited 250 ms for processing expires before it can update the PF. `--frames` counts completed estimates, including warmup. Without a frame limit, use SIGINT or SIGTERM to end capture. The first eight estimates initialize the running filter and appear with `warmup: true`. The runtime then collects and freezes the Python heap, continues with the same filter state, and requests an allocator trim every 64 subsequent completions on glibc. Add `--diagnostics` for admission counts and heap events on stderr.

## Read an estimate

`frame` is the consecutive PF update number. `pair_index` identifies the source pair or scheduled live tick. The two `source` entries are ordered r0, r1. Each entry’s `index` is the original row or tick. Each also records its timestamp, timestamp validity, heading and mount. Archived pairs with missing or repeated clocks still advance the causal filter when their geometry identifies a written row. For live latency, subtract `scheduled_monotonic_ns` from `estimated_at_monotonic_ns`. `ready_monotonic_ns` marks the handoff from capture.

`mean[0]` is the north-referenced bearing in radians. `mean[1]` is angular rate in radians per filter update. The filter advances one step per accepted observation, so gaps between live ticks do not change that step. `variance` contains the corresponding per-component variances. `heading_source` distinguishes archive, fixed bench and external pose input.

The production replay was checked against original IQ, model inputs and outputs, and PF state on two August 7 recordings. On pispf01 the same command also ran with a recorded USB input fixture and the two physical receivers. The comparisons hold the seed fixed within each CPU platform. [Production replay verification](../benchmarks/pi_gc_freeze_4hz/production_replay/README.md) · [Pi device results](../benchmarks/pi_gc_freeze_4hz/production_replay/pi/README.md) · [Earlier 30-minute live timing and memory comparison](../reports/2026_12_03_pi_4hz_gc_freeze.md)
