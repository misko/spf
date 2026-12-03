# Verify recorded ROVER replay parity

Use Python 3.11 to check the frame evidence and print the verdict.

```sh
python3.11 benchmarks/pi_gc_freeze_4hz/replay/verify_recorded.py \
    --evidence benchmarks/pi_gc_freeze_4hz/replay/evidence.json.gz
python3.11 benchmarks/pi_gc_freeze_4hz/replay/test_verify_recorded.py
```

The comparison uses source rows 0–79 from the 684-pair capture-native recording `rover_20260807_012743_c94d6e7c`. Each pair has two receivers with two channels of 524,288 complex64 samples per receiver. Every arm uses the CPU FP32 paired 100k checkpoint and the stock 32,768-particle causal filter with seed 0. The filter processes the same eight warmup observations before the 72 measured observations.

| Arm | Window cadence | Renderer | Collector | Allocation policy |
| --- | --- | --- | --- | --- |
| Original | 2 Hz | Frozen pre-promotion DSP | Stock copies | Default automatic GC |
| Stock | 4 Hz | Promoted DSP | Stock copies | Default automatic GC |
| Freeze | 4 Hz | Promoted DSP | Owned IQ | One generation-2 collection and freeze after warmup, automatic GC, glibc trim every 64 measured completions |

The original arm passes the archived snapshot fields through the stock collector. The two 4 Hz arms run the inference snapshot function and retain the archive's pose, RF metadata, and IQ. The renderer receives `None` for the two fields used by recording, `avg_phase_diff` and `iq_power_dbfs`. The verifier checks these omissions in each arm. It compares the remaining rendered fields, the full model inputs and heads, the north-rotated paired likelihoods, and the particle filter outputs by dtype, shape, and byte digest where applicable. It also compares the actual particle states, weights, resampling indices, and RNG states after each observation. The 2 Hz cadence gives the pre-promotion renderer time to process every observation. The filter advances one fixed step per observation in all three arms.

Each arm runs in a fresh process on pispf01 at nice +19. The replay opens the archive read-only, uses replacement receivers, and fails if it attempts to open a radio context. The check measures numerical parity for the selected recording. It uses archive input and skips USB acquisition.

## Isolate the GC freeze

A fourth Pi process replayed all 80 pairs through the same 4 Hz owned-IQ path as the freeze arm. It performed the same full post-warmup collection and the same allocator trim at measured pair 64. The only policy change was omitting `gc.freeze()`. Both runs produced identical neural outputs, PF particles, weights, RNG states and all 29 sets of resampling indices. Eight pairs completed after the successful trim in each arm. [Matched comparison](collect_only_parity.json)

```sh
python3.11 benchmarks/pi_gc_freeze_4hz/replay/verify_collect_only.py \
    --reference benchmarks/pi_gc_freeze_4hz/replay/evidence.json.gz \
    --control benchmarks/pi_gc_freeze_4hz/replay/collect_only.json.gz
```

To repeat the matched control on the Pi after running the three reference arms, copy `run_collect_only.py`, `run_collect_pi.sh`, `run_recorded.py` and `verify_recorded.py` into a fresh job directory. From there run `nice -n 19 bash run_collect_pi.sh "$reference_job/results/freeze.command.txt"`, where `reference_job` points to the completed three-arm job. [Control runner](run_collect_only.py)

## Rerun on pispf01

Copy [run_recorded.py](run_recorded.py) and [run_pi.sh](run_pi.sh) into a new directory on the Pi. Run `nice -n 19 bash run_pi.sh` there. The script pins CPU affinity to cores 0–3 and puts its logs, caches, and temporary files in that directory. It compares protected file fingerprints and inventories before and after the replay.

The script uses these existing archives and runner copies under `/home/pi/spf-benchmark`.

| Pi input | Repository source or required artifact |
| --- | --- |
| `2026_11_28_fp32_paired_100k` | Capture-native `input/capture.zarr` and `input/capture.yaml`, `reference/native.json` and `native.npz`, `model/config.yml` and `checkpoint_e1_s100000.pth`. The replay checks the original 80 IQ digests per receiver and the manifest, config, and checkpoint hashes. |
| `2026_11_29_dsp_promotion/{baseline,promoted}` | Both frozen SPF source trees. The baseline substitutes the [pre-promotion segmentation](../../pi_dsp_promotion/verification/original_segmentation.py) and [pre-promotion window preprocessing](../../pi_dsp_promotion/verification/original_windowed_preprocessing.py) modules. The remaining modules used by the renderer, model wrapper, and filter have the same fingerprints in both trees. |
| `2026_12_02_collector_ab.Nhs79U/replay/run.py` | [Paced archive replay](../../pi_oneblock_4hz/replay/run.py) |
| `2026_12_02_buffer_4hz.Tj6qxM/probes` | [Admission modules](../../pi_admission_4hz/probes/) `live.py`, `admission.py`, and `queue_adapter.py` |
| `2026_11_29_no_record/runner` | [Archive fixture loader and live adapter](../../pi_no_record/runner/) `replay.py` and `io_overlap_run_live.py` |
| `2026_12_02_handoff_4hz.pIwrd4/runner/run.py` | [Snapshot handoff](../../pi_handoff_4hz/runner/run.py) |
| `2026_12_03_gc_freeze_4hz.x8kbdp/cpu` | [Inference snapshot](../../pi_oneblock_4hz/cpu/snapshot.py) and [owned-IQ collector](../../pi_oneblock_4hz/cpu/collector.py) |
| `2026_12_03_gc_freeze_4hz.x8kbdp/runner` | [Allocator trim](../../pi_oneblock_4hz/runner/run_trim.py) and [GC adapter](../runner/run_gc_freeze.py) |

Use the existing `/home/pi/spf-virtualenv/bin/python`. The [comparison runner](run_recorded.py) and [paced replay runner](../../pi_oneblock_4hz/replay/run.py) pin the SHA-256 hashes of the imported adapters, DSP modules, and model files. [Parity result](parity.json)

Copy the new run's `results` directory to the machine where you will verify it. Run the verifier with `--runs /path/to/results` to read the three full traces and `--save-evidence /path/to/evidence.json.gz` to export compact evidence. To repeat the historical check, also pass `--historical-stock /path/to/trial_off_01_baseline/frames.jsonl` from the 2026-11-29 DSP promotion results. The verifier pins that 72-row artifact's SHA-256 and checks the IQ, timestamps, RSSI, gains, likelihoods, and particle filter mean and variance recorded there.
