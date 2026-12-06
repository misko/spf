# Freezing the Python heap after warmup on Raspberry Pi 5

**Collecting and then freezing delivered 7,200 of 7,200 scheduled estimates. Collecting alone delivered 7,198.** The worst output gap fell from 655.6 to 391.1 ms and peak resident memory fell by 72.8 MiB in this comparison. Typical timing and growth of the memory still resident after allocator trims were similar. [Verified side-by-side results](analysis/comparison.json)

The no-copy collector previously delivered 7,196 of 7,200 estimates in 30 minutes, with a 717 ms worst gap between estimates. A separate stock-collector trace caught a natural generation-2 collection occupying 429 ms of a 501 ms model-forward interval. The next experiment asks whether freezing the warmed-up Python object graph reduces missed opportunities and long output gaps, and what it costs in memory. [Historical baseline results](analysis/comparison.json) · [Earlier timed GC trace](evidence/previous_generation2.json)

## Comparison

Each arm starts in a fresh Python process on Raspberry Pi 5 at nice +19. Both use the no-copy collector, recording off, the same two Pluto+ receivers, two in-flight pairs, 4 Hz admission, the same FP32 100k paired model and the 32,768-particle causal PF with seed 0. After eight completed warmup pairs and before the first timed tick, each arm performs one explicit `gc.collect(2)`. The second arm then calls `gc.freeze()`. Automatic GC continues in both arms, and the existing allocator trim runs after every 64 scored completions. Allocator trim returns unused pages to the OS and is separate from Python GC.

Each arm ran for 1,800 scored seconds and offered 7,200 acquisition opportunities. Collect-only runs first and collect-plus-freeze second. The two live RF input sequences can differ. Successive PF completion timestamps measure output gaps. Tick-to-PF latency measures an estimate from its own scheduled acquisition. Memory comparisons cover process peak RSS, scored first and last RSS, anonymous RSS after allocator trim and minimum available system memory. Startup action timings and measured-window pauses are reported separately.

## Results

| Metric | Collect only | Collect then freeze |
|---|---:|---:|
| Completed estimates / opportunities | 7,198 / 7,200 | 7,200 / 7,200 |
| Skipped before USB | 2 | 0 |
| Output gap, median / p95 / p99 | 250.1 / 264.5 / 280.4 ms | 250.0 / 264.2 / 281.4 ms |
| Worst output gap | 655.6 ms | 391.1 ms |
| Tick to its own PF estimate, p95 | 369.3 ms | 367.9 ms |
| Estimates taking over 500 ms from their own tick | 2 | 0 |
| Generation-2 pauses while scoring | 1 × 388.4 ms | 92.6 ms and 117.2 ms |
| Peak process RSS (OS high-water mark) | 1,718.4 MiB | 1,645.6 MiB |
| First → last scored monitor RSS | 765.3 → 1,383.6 MiB | 765.0 → 1,338.3 MiB |
| First → last anonymous RSS immediately after trim | 513.7 → 874.6 MiB | 514.4 → 871.8 MiB |
| Lowest sampled system memory available | 2,333.8 MiB | 2,404.4 MiB |

Every accepted capture produced a distinct estimate and a verified PF update. Each arm had one last estimate finish during drain. Every estimate took longer than 250 ms from its own scheduled capture. Overlapping stages let an estimate finish roughly every 250 ms. [Collect-only ledger](evidence/results/live_gc_collect/windows.json) · [Freeze ledger](evidence/results/live_gc_freeze/windows.json) · [Recomputed timing](analysis/comparison.json)

### What happened during the worst gaps

At approximately 23 min 10 s, both processes began a generation-2 collection on the same processed frame (5,568) and reclaimed 713 objects. With collect-only it took 388.4 ms, inside a 450.9 ms observed forward and the 655.6 ms worst output gap. The runner skipped tick 5,562 while acquisition was busy and tick 5,563 after both downstream slots filled. With freezing that collection took 92.6 ms, the observed forward took 166.9 ms, and both ticks were accepted. The freeze arm’s worst gap came later, when a 117.2 ms collection overlapped its 391.1 ms gap. A collection still caused observable delay even though the pipeline admitted every scheduled pair. [GC and gap correlations](analysis/comparison.json)

The common full collection after warmup took 400.9 ms and 402.3 ms, respectively, before either scoring clock started. The freeze call then took about 4 μs and initially moved 578,679 tracked objects into Python’s permanent generation. The frozen count was 578,216 at drain and returned to zero after unfreeze. Automatic GC remained enabled during both runs. [Control policy record](evidence/results/live_gc_collect/gc_freeze.json) · [Freeze policy record](evidence/results/live_gc_freeze/gc_freeze.json)

### Memory and interpretation

Both arms completed 112 allocator trims. From the first to last trim, anonymous RSS grew by **361.0 MiB** with collect-only and **357.3 MiB** with freezing. The lower process peak in the freeze arm therefore coexisted with nearly the same growth in the underlying resident footprint. Peak sampled temperature was 73.25 °C in both arms, with no active throttling reported. This comparison used one 30-minute run per policy in fixed order. The freeze arm began with a warmer Pi, and the paired RF inputs came from separate live sessions. [Verified memory and host counters](analysis/comparison.json)

![Minute-by-minute process RSS, available system memory and post-trim anonymous RSS across both policies and the earlier no-copy baseline](analysis/memory.png)

Collect-then-freeze is the better-supported candidate for the next recording-off endurance evaluation. A longer repeat can test whether the zero-skip result holds and whether the post-trim memory slope eventually flattens. The installed environment, weights, configs and core code were preserved. Both radios were verified at their original four-block depth after scoring, and all 78 mirrored evidence files matched their Pi checksums. [Preservation summary](evidence/results/preservation_summary.json) · [Radio depth verification](evidence/results/depth_after.json) · [Original mirror checksums](evidence/evidence.sha256)

Use the reproduction guide to recalculate the reported statistics and regenerate the plot from the committed data. [Reproduction guide](README.md)
