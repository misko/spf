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
