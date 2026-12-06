# Delivering a bearing estimate at 4 Hz on a Raspberry Pi 5

On pispf01, collecting and then freezing Python’s warmed-up heap delivered **7,200 estimates in 7,200 scheduled opportunities**. Collecting alone delivered **7,198**. The typical gap between outputs was 250 ms with either policy. The longest gap fell from 656 to 391 ms in these two 30-minute runs. [Benchmark report and evidence](../benchmarks/pi_gc_freeze_4hz/report.md)

## Live capture with recording off

Two Pluto+ radios each supplied two receive channels. The receiver handed ownership of decoded IQ to the next stage without an extra copy. The runner allowed two pairs in flight, used the FP32 100k paired network and updated a 32,768-particle causal absolute-north filter with seed 0. Both processes ran at nice +19. Each completed eight warmup pairs and a full Python garbage collection before the first scored tick. Only the second process then called `gc.freeze()`. Both continued automatic collection and called the allocator trim after every 64 scored completions.

| Metric over 30 minutes | Collect once | Collect once and freeze |
|---|---:|---:|
| Estimate completions / scheduled opportunities | 7,198 / 7,200 | 7,200 / 7,200 |
| Skips before USB transfer | 2 | 0 |
| Time between estimates, p95 | 264.5 ms | 264.2 ms |
| Longest time between estimates | 655.6 ms | 391.1 ms |
| Scheduled capture to its own PF estimate, p95 | 369.3 ms | 367.9 ms |
| Peak process memory | 1,718.4 MiB | 1,645.6 MiB |
| Anonymous memory growth from first to last allocator trim | 361.0 MiB | 357.3 MiB |

The pipeline overlaps acquisition and inference. Every estimate took more than one 250 ms period to travel through it. Each arm finished its final accepted pair during drain. Output cadence describes how often a consumer gets an update. Capture-to-estimate latency describes how long that consumer waits for the result of a particular tick.

At processed frame 5,568, generation-2 collection took 388.4 ms with collection alone and 92.6 ms with freezing. The longer pause overlapped the first missed acquisition opportunity. The downstream queue was still full at the next opportunity. Typical output spacing changed little. Each policy ran once, in fixed order, with separate live inputs and different starting temperatures. The lower peak memory with freezing still included 357 MiB of growth after trims. These measurements support a longer endurance test before selecting a deployment policy.

![Process resident memory, available system memory and anonymous memory after each allocator trim during the 30-minute runs](../benchmarks/pi_gc_freeze_4hz/analysis/memory.png)

## Recorded-data comparison

We replayed the August 7 RO3 recording starting at 01:27:43, preserving its original receiver order, timestamps, headings and antenna mounts. Each pair contains two receivers with two channels and 524,288 complex IQ samples per channel. The control used the DSP implementation from before the beamforming and detrending optimizations and the original copying collector. The candidate used the optimized DSP, no-copy collector, post-warmup GC freeze and periodic allocator trim. Both used the same FP32 step-100,000 weights and the same seed-0 causal PF. Runs were compared within each machine to keep the Torch RNG implementation fixed.

| Same-input check | Coverage | Result |
|---|---:|---|
| Kalman, original vs optimized, full recording | 684 pairs, 147 resampling steps | Every detrended IQ array, window beam and statistic, model input, both neural heads, north likelihood, and PF state matched byte for byte. |
| Pi, original vs optimized, including a copying-collector control | First 80 pairs, 29 resampling steps | Every inference feature, model input and head, north likelihood, particle, weight, resampling index, RNG state, and PF estimate matched at every frame. The first 72 also reproduced the saved pre-optimization Pi outputs. |
| Pi, no-copy collect-only vs no-copy collect-and-freeze, both at 4 Hz | Same 80 pairs | Both policies produced identical model and PF results through the eight pairs after allocator trim. [Controlled replay](../benchmarks/pi_gc_freeze_4hz/replay/collect_only_parity.json) |

The candidate completed eight Pi pairs after its first allocator trim and ten trims over the complete Kalman sequence. The two archive-only fields `avg_phase_diff` and `iq_power_dbfs` intentionally contain `None` in inference-only snapshots. The FP32 network consumes neither field. On the Pi the original renderer ran at 2 Hz to process every scheduled input and the candidate ran at 4 Hz. Kalman streamed the full recording in order without pacing. Both tests start from recorded IQ. [Pi replay and verifier](../benchmarks/pi_gc_freeze_4hz/replay/README.md) · [Full-record replay and verifier](../benchmarks/pi_gc_freeze_4hz/full_replay/README.md)

### Bearing accuracy against GPS

Receiver 0 used a 180° mount in the historical batch starting at frame 0 and a 0° mount in the raw capture. Receiver 1 used 90° in both. The batch also used cached features and batched model forwards. The table scores the saved seed-0 tracks against the same GPS-derived bearings on all 684 pairs.

| Receiver geometry and pipeline | RMSE | Median absolute error | p90 absolute error |
|---|---:|---:|---:|
| Historical batch | 46.88° | 17.09° | 95.60° |
| Original capture-native pipeline | 121.35° | 124.16° | 172.30° |

Both fresh Kalman tracks also reproduced the previously saved capture-native PF mean and variance on **all 684 frames**, including the difficult interval starting at frame 466. The optimized implementation preserves the original capture-native track, including its large bearing errors on this recording. The replay establishes equivalence for this checkpoint, geometry, seed and recording. [Historical track and GPS verification](../benchmarks/pi_gc_freeze_4hz/full_replay/history/verification.json) · [Recalculation script](../benchmarks/pi_gc_freeze_4hz/full_replay/history/compare.py)
