# Pi 5 dual-Pluto acquisition profile

The current fresh-buffer path occupied the capture slot for a median of **447.1 ms with recording off** and **446.2 ms with recording on**. Native IIO buffer creation, refill and destruction took about **50 ms, 151 ms and 76–89 ms** on the receiver that returned last. The receiver thread used very little CPU during those calls. After the last IQ transfer was reaped, that receiver still took a median of **238–241 ms** to return, including CPU work and buffer teardown. [Profile results](results.json)

## Capture stages

Each instrumented mode ran once. The tables use the last-returning receiver of each of eight scored pairs per mode. Each cell shows median wall time and CPU time for the receiving thread, in milliseconds. Nested rows are included to identify where the parent call spends time. The receiver clocks are sampled sequentially.

| Stage | Recording off, wall / CPU ms | Recording on, wall / CPU ms |
|---|---:|---:|
| PyADI `sdr.rx()` | 257.8 / 59.8 | 255.3 / 57.2 |
| ↳ Native IIO buffer create | 50.0 / 0.25 | 50.2 / 0.26 |
| ↳ Native IIO refill | 150.7 / 2.43 | 150.5 / 2.58 |
| ↳ Channel extraction after refill | 29.2 / 29.1 | 26.9 / 26.9 |
| ↳ PyADI complex reconstruction | 27.8 / 27.8 | 27.5 / 27.5 |
| Four RSSI and gain reads with metadata assembly | 3.0 / 0.63 | 3.0 / 0.60 |
| Native IIO buffer destroy | 76.3 / 0.10 | 89.2 / 0.15 |
| Complex64 assembly and power | 32.6 / 32.5 | 27.0 / 27.0 |
| IQ and metadata validation | 4.6 / 4.6 | 4.9 / 4.9 |
| Snapshot construction and phase | 58.8 / 58.7 | 57.4 / 57.4 |
| IQ hash and receiver return | 6.3 / 6.3 | 6.1 / 6.1 |
| Receiver entry to return | 439.2 / 162.4 | 441.6 / 152.3 |

The four native channel reads account for 24.9 ms off and 23.1 ms on inside channel extraction. The snapshot interval includes `get_avg_phase_fast2`; the legacy conversion interval includes the power calculation. This probe times those two intervals as units. Thread CPU accounts for the observed receiver thread. The rest of the wall interval can include waits, descheduling or work elsewhere. [Profile instrumentation](probe.py) · [Frozen acquisition implementation](../../pi_admission_4hz/probes/live.py)

The same pair acquisition metric had medians of 442.6 ms off and 445.3 ms on across the earlier five uninstrumented trials and 320 scored pairs per mode. The instrumented ranges were 441.1–466.0 ms off and 439.4–457.9 ms on. The short profiles localize costs. They provide no basis for a recording-mode effect on acquisition. [Prior 4 Hz admission study](../../pi_admission_4hz/report.md) · [Profile and baseline ranges](results.json)

## USB chronology

Both radios negotiated 480 Mb/s on distinct Pi root buses. The userspace observer paired each URB submission with its reap. All 32 scored receiver calls across the two modes followed the same USB sequence.

| Step, last-returning receiver | Recording off, median | Recording on, median |
|---|---:|---:|
| Create, first 2-byte bulk reply submit to reap | 49.1 ms | 49.3 ms |
| Refill, first 8-byte bulk reply submit to reap | 16.5 ms | 16.5 ms |
| Receiver entry to first IQ payload submit | 67.0 ms | 67.1 ms |
| First IQ payload submit to fourth payload reap | 133.9 ms | 133.7 ms |
| Fourth payload reap to native refill return | 40 µs | 48 µs |
| Fourth payload reap to PyADI return | 56.9 ms | 54.2 ms |
| Destroy, final zero-data endpoint-zero control URB submit to reap | 75.9 ms | 88.8 ms |
| Fourth payload reap to receiver return | 238.1 ms | 240.7 ms |

Each refill returned 4 MiB, carried by four serial 1 MiB bulk-IN URBs per radio. The 64 data URBs per mode took a median of 33.6 ms off and 33.3 ms on from submit to reap. The sum of the three gaps between one payload reap and the next payload submission was 0.13 ms off and 0.19 ms on at the median. The two radios' payload-URB intervals overlapped for a median of 129.8 ms per pair in both modes. One radio delivered about 30 MiB/s during its observed payload interval. A 4 Hz rate with the same payload requires 16 MiB/s per radio on average. [USB results](results.json) · [Qualified usbfs observer](../../pi_admission_4hz/probes/usb_bytes.c)

Nearly all native create time was inside the first small bulk reply. Nearly all native destroy time was inside the final zero-data control exchange. By call order, the transfers are consistent with the libiio 0.24 IIOD open reply, the initial refill response and the closing USB pipe control. That mapping is an inference from the published source and observed lengths. USB request payloads, kernel completion timestamps, physical bus utilization, and time within the gadget, IIOD, DMA and RF path remain unmeasured. [libiio USB open and close](https://github.com/analogdevicesinc/libiio/blob/v0.24/usb.c#L229-L317) · [IIOD refill protocol](https://github.com/analogdevicesinc/libiio/blob/v0.24/iiod-client.c#L658-L711)

Each mode reaped 67,114,432 USB data bytes from scoring through drain, including 67,108,864 bytes of logical CS16 IQ. Creation accounted for 832 bytes, metadata 3,664 bytes and destruction 336 bytes. The observer matched every scored URB to an admitted receiver call and reported no trace loss or transfer errors. USB data byte counts exclude wire framing. [Trace verification and bytes per phase](results.json)

## What the profile establishes

Acquisition kept the pending slot occupied at half the offered 250 ms opportunities in both profiles. Even with the two measured native lifecycle intervals subtracted independently from each receiver and the later adjusted return chosen per pair, arithmetic yields **320.7 ms off** and **313.4 ms on** at the median. The lowest adjusted pair durations were 305.8 and 304.3 ms, respectively. This calculation holds every remaining interval fixed. A persistent receive path could change refill timing, host work and IQ age, and was outside this profile. Hardware sample age, inter-radio sample alignment, and sample loss remain unmeasured. [Pair timing](results.json)

## Execution and verification

The probe ran in an isolated job on `pispf01` at nice +19 on cores 0–3. It reused the qualified admission runner, promoted DSP, eager FP32 checkpoint, seeded PF, and the same two radios through PyADI and libiio 0.24. It issued 16 scored opportunities after eight accepted warmup pairs per mode. The radio state readbacks and USB identities matched before and after, and runner hashes matched. Both modes completed eight scored estimates with eight busy skips and no errors. The recording-on job closed and reopened its archive and verified all 32 written receiver arrays, including warmup. No recording-off archive was created. Pi clock samples during scoring were about 2.40 GHz without active throttle bits. [Original settings and runner](../../pi_admission_4hz/report.md) · [Profile verification](results.json)

The first instrumented launch encountered a Python name-mangling error in an inserted marker before scoring. The saved profile uses the corrected probe, with separate output and cache directories. It runs the same acquisition code with in-process observation of the existing Python and native IIO call boundaries. The usbfs observer runs in the same process. The command wraps the frozen runner through the qualified watchdog, with the original bundle, source, bindings and thread environment.

```sh
nice -n 19 taskset -c 0-3 env SPF_USB_AUDIT_LOG="$job/raw/profile_off.usb.tsv" \
    /lib/ld-linux-aarch64.so.1 --preload "$observer" "$python" -B -u \
    "$job/probe.py" "$prior/probes/live.py" "$job/raw/profile_off.stages.json" \
    --bundle "$bundle" --source "$promoted" --bindings "$job/probes/radio_bindings.json" \
    --out "$job/results/profile_off" --ticks 16 --warmup 8
```

The recording-on run used separate output names and added `--record`. The published evidence contains the stage timestamps, USB transfer lengths, host monitor rows, radio readbacks and frame metadata needed to recompute both profiles. The original IQ archive stays on the Pi. [Measurement inputs](evidence)

```sh
nice -n 19 python3 -B benchmarks/pi_4hz_capacity/profile/summarize.py benchmarks/pi_4hz_capacity/profile/evidence
```
