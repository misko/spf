# Production entry point on pispf01

The device checks used the installed ARM64 Python 3.11.2 environment and the FP32 step-100,000 checkpoint at nice +19 on cores 0–3. The job kept its source, cache, scratch and results in a separate directory. The preserved source fingerprints, command lines, environment and file checks are in [run provenance](evidence/provenance.json).

- **Recorded RO3.** The production `replay` command matched the original Pi run on all 80 ordered pairs, including eight warmups. The two receiver rows, timestamps and IQ hashes, collated model inputs, both neural heads, north likelihoods, PF mean and variance, and particle state and weights were byte-exact. The replay reached allocator trim on scored pair 64 and matched the original for the eight outputs after it. [Production replay trace](evidence/replay.jsonl.gz) · [Frozen original](../../replay/README.md)
- **Live with IIO loopback.** The production `live` command used the installed PyADI/libiio and two localhost IIO servers. The fixture redirected only the PyADI connection URI. Both native buffers opened and closed once, and each performed 17 refills of 4,194,304 bytes. The first refill on each radio primed capture. The remaining 16 pairs preserved the exact recorded IQ bytes through the native decoder. Each server observed the one-block request and four-block restoration. [Live trace](evidence/loopback.jsonl.gz) · [Transport transcript](evidence/loopback-transport.json)
- **Replay of the live loopback.** A separate production `replay` command used a small archive with the live fixture’s IQ, heading, per-radio timestamps, geometry, RSSI and gains. The loopback used fixed heading with absent GPS, and the fixture archive supplied zero GPS fields for the V7 schema. All 16 collated model inputs, both neural heads, north likelihoods, PF mean and variance, and particle state and weights matched byte for byte. [Matched replay trace](evidence/loopback-replay.jsonl.gz)

## Receive-only live bench run

Two attached Pluto+ receivers used their already qualified ordinary USB IIO settings with recording off and an explicitly supplied stationary bench heading of 0°. The readback verified 2.4 GHz LO, 30.72 MS/s and 18 MHz receiver bandwidth on both radios. Each started and ended with an empty idle queue, the original local scan mask and four ordinary kernel blocks. Static RX and TX settings matched the qualified readbacks. TX gains stayed at −80 dB with DDS off. Receiver 0’s second channel automatic gain readback changed from 55 to 59 dB while its `slow_attack` setting stayed in effect. [Live output](evidence/hardware.jsonl.gz) · [Radio readbacks and runtime diagnostics](evidence/hardware-run.json)

| Phase | Offered | Completed | Skipped before capture | Expired ready pairs |
| --- | ---: | ---: | --- | ---: |
| Cold warmup | 74 | 8 | 1 late offer, 1 capture busy, 64 downstream full | 0 |
| Scored | 72 | 72 | 0 | 0 |

The finite completion cap reserved one trailing tick per phase while the final admitted pair drained. The offered counts exclude those trailing ticks. The process froze the collected heap after warmup. Its `malloc_trim` at scored pair 64 returned `1`, and it delivered all eight subsequent estimates.

| Scored timing | p95 | Max |
| --- | ---: | ---: |
| Time between successive estimates | 262.3 ms | 298.2 ms |
| Scheduled tick to its own estimate | 351.0 ms | 392.4 ms |
| Pair ready to its estimate | 177.8 ms | 224.9 ms |

The timing uses the scheduler’s and inference engine’s monotonic timestamps. Output gaps span 71 intervals between the 72 scored estimates. Each estimate contributes one scheduled-to-estimate and one ready-to-estimate measurement. [Recomputed results](evidence/results.json)

The production scored window covered 72 consecutive 250 ms opportunities, about 18 seconds. The [30-minute experiment](../../report.md) covers the earlier long-run runner and compares its two memory policies.

## Verify in any Python 3.11 environment

From the repository root, run the standard-library verifier over the traces. Passing the full original Pi frame transcript adds the comparison of both north-rotated likelihoods using the archived numeric arrays. The remaining comparisons use the reference digests already in the repository.

```sh
pi_check=benchmarks/pi_gc_freeze_4hz/production_replay/pi
python3.11 -B "$pi_check/verify.py" \
  --production "$pi_check/evidence/replay.jsonl.gz" \
  --live "$pi_check/evidence/loopback.jsonl.gz" \
  --loopback "$pi_check/evidence/loopback-transport.json" \
  --live-replay "$pi_check/evidence/loopback-replay.jsonl.gz" \
  --hardware "$pi_check/evidence/hardware.jsonl.gz" \
  --hardware-run "$pi_check/evidence/hardware-run.json"
```

## Repeat on pispf01

Create a fresh job directory containing the repository’s `spf` package under `source/spf` and copy `run_on_pi.sh`, `hardware_state.py`, `live_loopback.py` and `loopback_archive.py` into the job directory. The runner uses the [qualified model and RO3 archive](../../replay/README.md) under `/home/pi/spf-benchmark` and the installed `/home/pi/spf-virtualenv/bin/python`.

```sh
nice -n 19 bash "$job/run_on_pi.sh" replay
nice -n 19 bash "$job/run_on_pi.sh" loopback
nice -n 19 bash "$job/run_on_pi.sh" hardware
```

The hardware command requires exclusive access and the exact qualified receive-only state. Its state probe reads the existing radio settings and checks the ordinary RX buffer depth before and after the production command. The loopback command talks only to localhost and builds the matched V7 archive inside the job. The verifier accepts raw JSONL traces as well as the compressed copies above.
