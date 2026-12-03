# Pi 5 dual-USB capture at a 4 Hz admission target

The prototype offered four opportunities per second and accepted **2.00 pairs per second** with recording on and off. It skipped **50%** of the opportunities while an earlier pair occupied the capture slot. Every scored admission produced an estimate. All 640 scored estimates exceeded both the 250 ms and 500 ms latency deadlines. [Trial order and exits](results/trial_order.tsv) · [Independent verification](review/admission_verification.json)

## Admission and latency

Five alternating trials per mode each scored 128 opportunities over 32 seconds. The p50 and p95 rows show the median of the five trial percentiles. Brackets give the trial range. Worst latency is the largest individual value across each mode.

| Scored metric | Recording off | Recording on |
|---|---:|---:|
| Admitted and completed | 320 of 640 | 320 of 640 |
| Busy skips before a new receiver call | 320 of 640 | 320 of 640 |
| Expired before admission | 0 | 0 |
| Stale after capture or incomplete pairs | 0 | 0 |
| Estimate cadence, trial range | 1.9841–2.0009 Hz | 1.9978–2.0014 Hz |
| Due to estimate p50 | 627.3 ms | 675.2 ms |
| Due to estimate p95 | 651.9 ms [644.1–661.0] | 699.5 ms [684.4–701.7] |
| Worst due-to-estimate latency | 684.3 ms | 733.4 ms |
| Dispatch to estimate p50 | 625.0 ms | 674.2 ms |
| Dispatch to estimate p95 | 648.8 ms [640.2–656.6] | 695.7 ms [684.0–699.1] |
| Worst dispatch-to-estimate latency | 684.2 ms | 731.0 ms |
| Acquisition p95 | 459.8 ms [453.9–466.2] | 460.3 ms [455.0–468.6] |
| Processing p95 | 195.9 ms [189.9–196.6] | 238.7 ms [235.5–242.4] |
| Ready to processing claim p95 | 36.2 µs | 37.2 µs |
| Older host refill to estimate p95 | 394.7 ms | 438.2 ms |
| Host refill skew p95 | 7.8 ms | 9.2 ms |
| Drain, median trial and range | 125.6 ms [124.3–369.8] | 183.0 ms [159.3–201.3] |

Acquisition occupied the pending slot at all 640 busy opportunities and took longer than processing for every completed scored pair. There were zero new receiver calls for skipped opportunities and zero receiver starts after their tick's admission deadline. Each trial finished one estimate during drain. The final recording-off trial had a 503.9 ms acquisition at tick 124. Tick 126 was busy, so the controller accepted the next pair at tick 127 and drained in 369.8 ms. [Admission verification](review/admission_verification.json) · [Final recording-off events](results/trial_05_off/admission_events.jsonl)

The prior paced 2 Hz study also completed about two estimates per second, with a median trial p95 of 660.2 ms off and 700.4 ms on for scheduled latency. The 250 ms admission study uses different capture times and live IQ. The earlier scores provide context for the observed latency and do not measure a speedup. Sustained device capture at 4 Hz remains untested. [Earlier live timing results](../pi_live_dual_usb/review/live_verification.json)

## Method

Each trial offered 128 absolute 250 ms capture opportunities over 32 seconds, after a separate eight-pair warmup. The scheduler reserved both radios only if the pending slot was free and the opportunity had yet to expire. The pipeline held at most one pending pair and one processing pair. Processing kept its slot until the PF estimate and both writer futures finished. A scored pair that waited at least 250 ms after both IQ snapshots were ready could expire when processing tried to claim it. That expiry already incurred USB I/O. A rejected opportunity before admission issued zero new receiver calls. Earlier admitted transfers could still be active at that opportunity's due time. [Protocol](protocol.md) · [Source review](review/source.md)

The runs used four Pi 5 cores at nice +19 and ordinary PyADI and IIO on the two existing dual-RX Pluto+ radios. USB `1.8.5` reported v0.63 and USB `3.4.5` reported v0.59. Both operated at 2.400 GHz, 30.720 MS/s, 18 MHz RF bandwidth, and slow-attack AGC. Each receiver captured two channels with 524,288 complex samples. The same promoted CPU renderer, eager FP32 paired checkpoint, and seeded 32,768-particle filter ran once per processing claim. The PF used its fixed `dt=1` for each processed observation. The fixed step and host refill timestamps leave wall-clock PF dynamics, RF sample age, receiver alignment, and hardware sample loss unmeasured. [Runner](probes/live.py) · [Radio preflight](results/preflight/radio_before.json)

## USB accounting

Each separate USB byte audit admitted and completed 8 of 16 scored opportunities. Both modes transferred **67,114,432 USB data bytes** from the start of scoring through drain. The observer counted kernel-reported USB transfer data lengths when userspace reaped completions. The parser matched USB device paths to serials and associated the bulk input with each admitted receiver call. USB packets, bus overhead, and physical link utilization require separate measurements. [USB observer](probes/usb_bytes.c) · [USB verifier](review/verify_usb.py)

| Bytes per audit, across both radios | Recording off | Recording on |
|---|---:|---:|
| Logical CS16 IQ for eight admitted pairs | 67,108,864 | 67,108,864 |
| Measured bulk IN, scoring through drain | 67,110,208 | 67,110,208 |
| Measured bulk OUT, scoring through drain | 4,224 | 4,224 |
| Measured total, scoring through drain | 67,114,432 | 67,114,432 |
| Measured total, full process | 134,309,625 | 134,309,625 |

The scored total was 696 bytes above logical CS16 IQ per admitted pair. Each pair accounted for 8 MiB of logical CS16 IQ, or 4 MiB per radio. The audit found no trace loss, unmatched URBs, USB transfer errors, or scored bytes outside the admitted calls. The full-process totals include setup, warmup, and shutdown. The timing trials used no USB instrumentation. [Recording-off USB trace](raw/byte_audit_off.usb.tsv) · [Recording-on USB trace](raw/byte_audit_on.usb.tsv)

Each 32-second timing run requested **512 MiB of logical IQ**, or 16 MiB/s across both radios. Issuing a receive for all 128 opportunities would have requested 1,024 MiB. The 64 busy opportunities each represented an 8 MiB logical request that the scheduler skipped. The measurement of actual USB data bytes covers the four-second audits and their drain. [USB verification](review/usb_verification.json) · [Admission verification](review/admission_verification.json)

## Host and recording checks

| Host metric | Recording off | Recording on |
|---|---:|---:|
| Scored CPU, median trial in core equivalents | 1.81 [1.74–1.83] | 2.11 [2.05–2.12] |
| Process peak RSS, median trial | 0.843 GiB | 1.171 GiB |
| Sampled temperature range | 50.7–60.6 °C | 39.2–62.8 °C |
| Sampled ARM clock | 2.40 GHz | 2.40 GHz |

The host preflight and timed samples reported `0xe0000`. Those bits record past limiting and throttling. No sample showed an active throttle bit. [Host samples in the verification](review/admission_verification.json) · [Raspberry Pi status bit definitions](https://www.raspberrypi.com/documentation/computers/os.html#get_throttled)

Timed recording-on runs closed and reopened five archives and matched all 720 written IQ arrays, including warmup. Each archive allocated about 0.331–0.332 GiB. Readback verified dense written indices and the empty timestamp markers in unused capacity. The archives contain the pairs that reached processing. The recording-on audit matched 32 more IQ arrays. The recording-off audit's setup and store tripwires held, and none of the recording-off timing runs created an archive. [Example reopened IQ hashes](results/trial_01_on/archive_hashes.json) · [Archive checks](review/admission_verification.json)

An offline audit replayed the 16 written pairs from the recording-on USB audit in the same order, including eight warmup pairs. The baseline and promoted renderer outputs, including `all_windows_stats`, matched exactly on that input. Both replays also matched the live model and PF results. The offline run used the pinned replay implementation and a job-local adapter for empty legacy metadata arrays. [Matching-IQ parity](results/archived_live_parity.json) · [Replay adapter](probes/replay_audit.py)

## Cold-start attempts

The first two recording-off USB audit launches exited before scoring with two warmup admissions and one completed estimate each. Their first render took 16.05 and 16.09 seconds to publish both features. The remaining warmup pair exceeded the 12-second drain limit after the warmup window closed. The byte audits used the same eight accepted warmup pairs as the timing trials after those failures, while keeping a four-second scored window. The first render in each successful timing trial still took 15.96–16.26 seconds. The timed results describe operation after this startup work. [First attempt](raw/cold_byte_audit_first_attempt/byte_audit_off/windows.json) · [Second attempt](raw/cold_byte_audit_retry_attempt/byte_audit_off/windows.json)

## Preservation

The original Pi workspace check matched fingerprints for the model and capture configurations, checkpoint, source trees, checkout source and index, interpreter, virtual environment, and governor. The local comparison verified 5,828 protected paths, Git HEAD, and the index. The original verifier checked 236 mirrored evidence hashes and 14 runner hashes. The public evidence verifier checks the published files against their original hashes and compares the saved preflight and postflight radio readbacks. [Original admission verification](review/admission_verification.json) · [Local preservation result](verification/local_after.json) · [Published evidence manifest](raw/published_evidence.sha256) · [Runner manifest](raw/runner.sha256)

Use the evidence checks to recompute the admission, timing, USB, archive readback, and replay comparisons. [Verification commands and prerequisites](README.md)
