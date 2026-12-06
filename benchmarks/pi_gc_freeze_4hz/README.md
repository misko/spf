# Reproduce the Pi GC-freeze comparison

The report compares two recording-off, 30-minute live arms on a Raspberry Pi 5 with dual Pluto+ receivers. Each arm collects generation 2 after warmup. The second arm freezes the remaining tracked objects before scoring. [Results and methods](report.md)

## Check inference against the original implementation

The recorded-data checks use one August 7 RO3 recording, FP32 checkpoint 100k and PF seed 0. The paced Pi replay covers the first 80 pairs. The Kalman replay streams all 684 and checks them against previously saved capture-native outputs. Both directories include a verifier that runs on the published frame digests. [Pi replay](replay/README.md) · [Full-record replay](full_replay/README.md) · [Results and GPS comparison](../../reports/2026_12_03_pi_4hz_gc_freeze.md)

## Recalculate the published results

From the repository root, use Python 3.11 or later. The calculation uses only the standard library.

```bash
sha256sum -c benchmarks/pi_gc_freeze_4hz/analysis/runner_sources.sha256
python3 -B benchmarks/pi_gc_freeze_4hz/analysis/recheck.py
```

The command should show 7,196 historical, 7,198 collect-only, and 7,200 collect-plus-freeze estimates out of 7,200 opportunities each. The worst gaps should be 717.1, 655.6, and 391.1 ms.

The committed gzip files contain one row per scored opportunity, with due and decision times, outcome, and forward and completion timestamps for admitted pairs. They also contain PF-update tick numbers, watchdog counters, and anonymous RSS after each allocator trim. Relative timestamps use nanoseconds from the start of the measured window. The original per-arm GC callbacks and window records supply the policy timing and drain boundaries. The checker reconstructs the report statistics, GC overlaps, and memory series and compares them with the saved full-trace analysis. [Numeric data](evidence/projection) · [Saved comparison](analysis/comparison.json)

With Matplotlib installed, regenerate the memory figure in a new output directory.

```bash
check_dir=$(mktemp -d)
MPLBACKEND=Agg python3 -B benchmarks/pi_gc_freeze_4hz/analysis/recheck.py \
    --plot "$check_dir/memory.png"
```

## Verify the full evidence mirror

The original mirror is required to audit IQ lineage, PF update ordering, capture ownership, protected input readbacks, and the Pi-to-workstation checksums. Its ledger, lifecycle, and frame files include more than 280 MB of measurements for the two GC arms. The retained manifests record their original digests. The committed comparison uses repo-relative paths and placeholders for the original launch locations. [GC mirror manifest](evidence/evidence.sha256) · [GC runner manifest](evidence/raw/live_gc_freeze.runner.sha256) · [Prior runner manifest](../pi_headroom_profile/collector/soak_evidence/raw/live_collector_owned_iq_soak.runner.sha256)

If you have the private mirror and the earlier owned-IQ baseline directory, point the unchanged verifier to them. Install PyYAML for the full-trace check and Matplotlib if you pass `--plot`. The baseline path names the trial directory containing `summary.json`; keep its sibling monitor file and the original enclosing `results` and `raw` directories.

```bash
check_dir=$(mktemp -d)
python3 -B benchmarks/pi_gc_freeze_4hz/analysis/verify_gc_soaks.py \
    --job "$GC_MIRROR" --baseline "$OWNED_IQ_BASELINE_TRIAL" \
    --out "$check_dir/comparison.json"

python3 -B benchmarks/pi_gc_freeze_4hz/analysis/recheck.py \
    --export --job "$GC_MIRROR" --baseline "$OWNED_IQ_BASELINE_TRIAL" \
    --projection "$check_dir/projection"

python3 -B benchmarks/pi_gc_freeze_4hz/analysis/recheck.py \
    --job "$GC_MIRROR" --baseline "$OWNED_IQ_BASELINE_TRIAL" \
    --projection "$check_dir/projection" --comparison "$check_dir/comparison.json"
```

The branch carries the exact GC adapter, owned-IQ collector, one-block, handoff, armed, admission, and decoder sources for the two scored arms. The runner checksum list maps their original digests to repo-relative paths. The historical scripts `pi/stage.sh`, `pi/run.sh`, and `pi/supervise.sh` preserve the launch for the original Pi layout. They depend on the archived one-block and prior collector jobs, the original Pi Python environment, the saved cache seed, and the previous postflight evidence. The hashed copies of the patched case wrappers preserve the original recorded bytes. [Source checksums](analysis/runner_sources.sha256) · [As-run launcher](pi/run.sh)

## Repeat the live comparison

Use the separate Pi launch instructions with the archived model/config bundle and the original two receivers. The bundle manifest records the device-independent input file hashes. The shipped SPF renderer files match the hashes recorded by both scored arms. [Pi launch instructions](portable-live.md) · [Protected input digests](evidence/results/preservation_summary.json)
