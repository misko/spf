# What it would take to sustain four live estimates per second on the Pi 5

The first missed deadline is in the radio read. Across 640 warm accepted pairs, the later of the two PyADI returns came more than 250 ms after dispatch every time. Acquisition and processing already overlap across successive pairs. The 4 Hz admission controller prevented a backlog and delivered about two complete estimates per second. Each rejected opportunity issued zero new receiver calls. [Admission results](../pi_admission_4hz/report.md) · [Timing reconstruction](stage_timing.json)

## Time budget

Each Pluto supplies two channels of 524,288 complex samples at 30.72 MS/s. Together the two radios deliver 8 MiB of CS16 per pair. At 4 Hz the Pi needs 16 MiB/s per radio, or 32 MiB/s total. The four channels sample in parallel for 17.07 ms per accepted pair. Accepting every opportunity would give 6.83% IQ time coverage. [Capture code](../pi_admission_4hz/probes/live.py) · [USB accounting](usb_timeline.json)

![Stage times for recording off and on, with 200 and 250 ms markers](stage_budgets.png)

Open dots are p50 and filled dots are p95. Each is the median of five trial percentiles. Each trial offered 128 opportunities and completed 64 scored pairs after warmup. Acquisition and processing can overlap **between** pairs. The end-to-end row follows one pair.

| Warm wall time, ms | Recording off p50 / p95 | Recording on p50 / p95 |
|---|---:|---:|
| Dispatch through both PyADI returns | 263 / 266 | 261 / 266 |
| Both PyADI returns through both prepared snapshots | 181 / 197 | 182 / 200 |
| Total acquisition | 444 / 460 | 443 / 460 |
| Render dispatch through both feature publications | 133 / 136 | 134 / 137 |
| FP32 paired forward | 39 / 48 | 83 / 89 |
| PF update and estimate, after observation checks | 3 / 5 | 3 / 8 |
| Processing claim through release, including both writers | 181 / 196 | 228 / 239 |
| Scheduled opportunity through estimate | 627 / 652 | 675 / 700 |

Stage percentiles refer to their own intervals. Six of the 320 recording-on processing intervals exceeded 250 ms. The off maximum was 223 ms. Once both snapshots were ready, the p95 wait for processing to claim them was under 0.04 ms in both modes. Changing queue depth alone offers little here. [Frame and ownership analysis](stage_timing.py) · [Distributions and counts](stage_timing.json)

## USB and host work

The earlier byte audits each captured eight scored pairs. On each radio the observer identified an exact 4 MiB payload from four 1 MiB bulk input requests. The first payload submission to final completion took approximately 134 ms per radio. The two transfers overlapped for approximately 130 ms per pair. The Pi uses separate 480 Mb/s root buses. Those measured spans imply roughly 30 MiB/s on each radio while fetching payload. That leaves a credible transport budget for 16 MiB/s per radio, provided the host can get fresh samples without doing the full setup and teardown every tick. Userspace submission and completion timestamps include scheduling and device waits. Physical link utilization and RF sample age require other measurements. [USB chronology and boundaries](usb_timeline.json)

The same traces place roughly 67 ms before the first payload submit and 52–55 ms between the last completion and PyADI return. A zero-data control transaction occupied most of the separate buffer-destroy interval. The uninstrumented critical receiver spent roughly 89 ms on teardown and 58 ms computing the phase summary and constructing the snapshot, at p50. IQ conversion, power calculation, benchmark checks and hashing add host work. A queued copy of stale input can age while all the host timestamps look healthy. [Live receiver](../pi_admission_4hz/probes/live.py) · [Legacy conversion and power](../../spf/sdrpluto/sdr_controller.py) · [USB trace reconstruction](usb_timeline.py)

### Fresh live profile on December 2

One instrumented run per recording mode used both Plutos at nice +19. Each offered 16 scored opportunities after eight warmup pairs, completed eight estimates, skipped eight busy ticks and reported zero processing errors. Both scored windows accounted for 67,114,432 USB data bytes. The recording-on archive reopened with all 32 IQ arrays verified, including warmup. The probe recorded monotonic time and the capture worker's own CPU clock around the installed native binding and Python work. The receiver in this table is the one that returned last for its pair. The earlier five trials per mode remain the source for service and latency percentiles. [Live measurements](profile/results.json) · [Probe](profile/probe.py)

| Last-return receiver, median ms | Off wall / CPU | On wall / CPU | Where the time goes |
|---|---:|---:|---|
| Native buffer create | 50.0 / 0.25 | 50.2 / 0.26 | Waiting for the open response |
| Native refill, including IQ transfer | 150.7 / 2.43 | 150.5 / 2.58 | Request/response and payload |
| Channel extraction after refill | 29.2 / 29.1 | 26.9 / 26.9 | CPU on Pi |
| Reconstruct complex arrays | 27.8 / 27.8 | 27.5 / 27.5 | CPU on Pi |
| Native buffer destroy | 76.3 / 0.10 | 89.2 / 0.15 | Waiting for the final USB control operation |
| Legacy conversion and IQ power | 32.6 / 32.5 | 27.0 / 27.0 | CPU on Pi |
| Phase summary and snapshot | 58.8 / 58.7 | 57.4 / 57.4 | CPU on Pi |

The last payload completion came within about 0.05 ms of native refill return. Channel extraction and complex reconstruction explain the following ~55 ms. The protocol sequence observed at create and destroy agrees with the host library source. These measurements locate the wait as seen by the Pi. They cannot divide firmware execution, scheduling and wire time inside an outstanding USB request. [Per-call verification](profile/summarize.py) · [libiio v0.24 USB backend](https://github.com/analogdevicesinc/libiio/blob/v0.24/usb.c#L184-L303)

Subtracting native create and destroy from **each receiver of each pair**, then taking the later adjusted return, leaves median acquisition at **321 ms off and 313 ms on**. Even the smallest adjusted pair exceeded 300 ms. This is arithmetic on current traces. A persistent buffer changes the data flow and could also change freshness or contention. A credible 4 Hz prototype therefore needs to test host decoding and snapshot preparation alongside buffer reuse. [Counterfactual calculation](profile/results.json)

## Compute and recording

Process CPU counters give approximately **902 core-ms per completed pair off** and **1,049 on** in the interior of the scored windows. At the same cost, four pairs per second would demand about **3.61 and 4.20 cores** on a four-core Pi. With a proposed 20% reserve the process budget is **800 core-ms per pair**, leaving a reduction of about **102 off and 249 on** before allowing for system work outside the measured process. This extrapolation includes the benchmark's checks and hashes. A real 4 Hz workload can change contention and per-pair cost. [CPU accounting](cpu_budget.json)

The main downstream costs are rendering and contention between IQ recording and Torch. In an earlier same-input Pi replay, the forward took 81 ms with normal thread-queue overlap, 76 ms when only the IQ write overlapped, and 37 ms when both writers finished before the forward. The median writer join after the wrapper in the current live trials is tiny. Simply delaying Torch until the writer finishes would move waiting onto the critical path. The evidence supports testing a cheaper lossless write or moving compression onto spare hardware. A faster storage device alone has no demonstrated saving here. [Controlled replay](../../rca/005-model-archive-contention/results/profile_summary.json) · [Live timings](stage_timing.json)

## Experiments in order

| Priority | Experiment | Decision it enables |
|---|---|---|
| 1. Prove fresh capture independently | On both Plutos, compare today's fresh-buffer read to a receive buffer kept open across ticks, using the same sample count, RF settings and paired admission credit. Include a deliberate stall and a skipped request. Use verified sample counters with host-time uncertainty, or an independent common timed input, to identify the first and last samples and bound inter-radio skew after the stall. Count actual USB bytes, age, repeated windows and hidden prefetch. | Keep buffer reuse only if it delivers fresh paired input and avoids transferring skipped payloads. The existing ordinary-IIO host timestamps cannot qualify this. The repository already has a metadata reader. The Pi's installed binding lacks the required `MetadataBuffer` API. Qualifying a separate binding or changing transport needs discussion first. |
| 2. Reduce host work per admitted pair | On identical retained raw bytes, compare the existing conversion against one deinterleave into owned contiguous complex64 storage. Check the scan layout, sign extension, channel order, ownership across refill, and all rendered fields. Time radio read, preparation and hashing separately. Try releasing the radio worker after it owns the IQ and handing metadata work to a bounded worker. | Measure the new radio service interval **and** total core-ms. Preserve RSSI/gain association, IQ power, phase and written rows. Moving a computation can enable overlap while consuming the same CPU. Keep the full hash and validation path as a separate audit in a timed-vs-audit trial. |
| 3. Establish downstream capacity | Drive the warmed processing path from memory with the full 256-window input at paced 4 Hz and then 5 Hz, with recording off and on. Compare the current writer to bounded, lossless deferred encoding. Measure peak buffer memory, full writer drain, output size, write rate and age of the oldest uncommitted pair. Reopen every recorded row. | Determine how much CPU each option saves with the FP32 weights, DSP and PF held fixed. Raw complex64 is 16 MiB/pair or 64 MiB/s at 4 Hz before compression. If recording cannot keep up, isolate the recorder on another host or provision measured storage and compute capacity for that workload. |
| 4. Qualify sustained operation | Keep absolute-time admission and pairwise skips. Run warm alternating 30-minute trials on both radios at nice +19, recording on and off, with a separate restart test. Track offered, admitted, transferred, estimated and durably retained pairs, USB bytes, RF age and skew, latency tails, throttling and writer backlog. | Require sustained results in both modes before deployment. Recheck the same captured IQ through the existing FP32 model and seeded PF. At 4 Hz, also validate the PF's fixed step per accepted frame against elapsed time on held-out replay before changing tracking behavior. |

The existing APIs expose buffer lifetime and receiver sample metadata as distinct controls. [PyADI receive buffers](https://analogdevicesinc.github.io/pyadi-iio/buffers/) · [libiio buffer lifecycle](https://libiio.github.io/libiio/v0.25/libiio/group__Buffer.html) · [Existing metadata reader](../../spf/direct_radio/iio_metadata.py) · [Existing PF loop](../../spf/filters/filters.py)

First compare four combinations of fresh or reused buffers and reference or single-pass decoding. That separates lifecycle savings from CPU savings on the same sample geometry. If reuse delivers old samples or transfers unrequested ones, the next transport design to evaluate is **device-side selection**. Each radio would retain the latest complete window locally, advertise a timestamp or generation, and transfer the matching pair only after the host has capacity. A paired generation, bounded ownership and an overwrite counter would make stale input visible. Current payload observations establish no such request contract on these two installed radios. Streaming every ADC sample to the Pi and discarding it there would require 245.76 MB/s per radio at the current settings.

The current model uses per-window phase statistics derived from IQ. Whole-buffer `avg_phase_diff` is separate and is written to the V7 archive. Deferring that calculation can release a radio worker sooner. Omitting it requires an explicit inference-only output contract and same-input tests. For recording, preserve its original value. A short-term comparison can keep the archive format fixed while measuring a copy reduction or writer scheduling. Changing the codec merits its own compatibility test and a storage-rate measurement. [Model input selection](../../spf/scripts/train_utils.py) · [Collector](../../spf/data_collector.py)

## Proposed deployment criteria

- **Cadence:** Four distinct fresh pairs and four estimates per second after warmup. A 30-minute run offers 7,200 opportunities per mode. Require zero unplanned skips and zero silently missing or mismatched rows during each nominal trial. In a separate overload trial, require intentional skips to be counted before USB and recovery to the current tick.
- **Reserve:** Target p99 below 200 ms for each independently overlappable stage and average process demand below 3.2 cores, then check whole-system load under simultaneous capture, render and recording. A 5 Hz capacity trial gives a direct check on the proposed reserve.
- **Freshness:** Report p50, p95, p99 and worst from sample time to estimate with timestamp uncertainty, alongside pair skew and tick-to-estimate latency. Four outputs per second can still arrive several hundred milliseconds after the samples. A 250 ms end-to-end requirement would need combined acquisition and processing improvements and its own pass criterion.
- **Startup and tracking:** Treat first-render compilation, historically around 16 seconds, as initialization. Start the service clock after readiness. Preserve on-disk IQ and same-input model/PF outputs for performance work, and separately qualify the physical-time tracking model at the new observation cadence.

## Reproduce the analysis

From the repository root, the following checks regenerate the results with Python's standard library. The published profile evidence contains the measurement inputs needed by the summarizer. The original raw IQ remains on the Pi.

```sh
set -o pipefail
cd benchmarks/pi_4hz_capacity
nice -n 19 python3 -B stage_timing.py | cmp - stage_timing.json
nice -n 19 python3 -B usb_timeline.py | cmp - usb_timeline.json
nice -n 19 python3 -B cpu_budget.py | cmp - cpu_budget.json
nice -n 19 python3 -B profile/summarize.py profile/evidence | cmp - profile/results.json
```
