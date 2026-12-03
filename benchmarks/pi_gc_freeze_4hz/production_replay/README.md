# Verify production replay against the original recordings

| Recording | Pairs | Receiver spacing |
| --- | ---: | ---: |
| August 7, 2026, 01:27:43 RO3 | All 684 | 43 mm |
| August 7, 2026, 01:15:15 RO1 | First 128, covering the saved reference | 35 mm |

The comparison runs the production command from archived IQ with the original receiver order, timestamps, headings, and mounts. It checks source identity, both neural heads, north likelihoods, and seed-zero causal particle-filter mean and variance against the saved references. The stock renderer also supplies the expected pre-collation beam and statistics arrays, collated model inputs, and particle and weight arrays. SHA-256 comparisons of numeric arrays include dtype and shape.

The production loader retains the archived V7 metadata. The stock benchmark constructs its snapshots from a smaller set of recorded fields. At RO3 frame 0, both receivers differed in fields such as `buffer_sequence`, `sample_sequence`, `gain_metadata_flags`, `gain_observation_db`, `rssi_metadata_valid`, and `stream_id`. The full rendered record comparison counts these differences. The beam and statistics comparisons cover the arrays before collation.

The actual production command must reject a copy of the capture YAML with receiver 0's mount rotated 180° before emitting any estimate. The earlier batch PF track provides a second control for the comparisons of mean and variance. It used a different receiver mount and model execution path.

The device run on pispf01 also checked 80 original Pi outputs and injected recorded IQ through the live libiio path. [Device validation](pi/README.md)

## Check the saved result

Run the standard-library verifier from the repository root. It recomputes the comparison from both compressed per-frame digest projections.

```sh
python3 -B benchmarks/pi_gc_freeze_4hz/production_replay/verify.py verify-published
```

The summaries record the model and reference file hashes, the source geometry, matched frame counts, and the first mismatch for each field. [RO3 evidence](ro3.json) · [RO1 evidence](ro1.json)

## Replay the original IQ

Run these commands from the repository root with the SPF dependencies installed. Set `archives` to the raw archive directory, `history` to the archived `raw_live_fp32_100k` results, and `model` to the original FP32 step-100,000 model directory. Use the same host and dependency versions for the stock and production runs.

```sh
archives=/path/to/raw
history=/path/to/raw_live_fp32_100k
model=/path/to/fp32/model
out=$(mktemp -d)
export NUMBA_CACHE_DIR="$out/numba"
export MPLCONFIGDIR="$out/matplotlib"
mkdir "$out/stock-ro3" "$out/stock-ro1"

ro3="$archives/rover_2026_08_07_01_27_43_nRX2_bounce_spacing0p043_tag_RO3"
ro1="$archives/rover_2026_08_07_01_15_15_nRX2_bounce_spacing0p035_tag_RO1"
stock=benchmarks/pi_gc_freeze_4hz/full_replay/replay.py
verify=benchmarks/pi_gc_freeze_4hz/production_replay/verify.py

nice -n 19 .venv/bin/python -B "$stock" --arm stock \
	--archive "$ro3.zarr.tmp" --capture-yaml "$ro3.yaml.tmp" \
	--manifest "$history/capture_native/full/rover_20260807_012743_c94d6e7c.npz" \
	--model "$model" --out "$out/stock-ro3"
nice -n 19 .venv/bin/python -B "$verify" compare ro3 \
	--archive "$ro3.zarr.tmp" --capture-config "$ro3.yaml.tmp" --history "$history" \
	--model "$model" --stock "$out/stock-ro3/stock.jsonl.gz" --out "$out/ro3"

nice -n 19 .venv/bin/python -B "$stock" --arm stock --pairs 128 \
	--archive "$ro1.zarr" --capture-yaml "$ro1.yaml" \
	--manifest "$history/capture_native/rover_20260807_011515_34affb13.npz" \
	--model "$model" --out "$out/stock-ro1"
nice -n 19 .venv/bin/python -B "$verify" compare ro1 \
	--archive "$ro1.zarr" --capture-config "$ro1.yaml" --history "$history" \
	--model "$model" --stock "$out/stock-ro1/stock.jsonl.gz" --out "$out/ro1"
```
