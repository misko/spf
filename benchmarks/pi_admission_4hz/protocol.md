# Dual-USB inference with 250 ms admission opportunities

Measure how often the existing live paired inference pipeline can accept a new pair when it gets a capture opportunity every 250 ms. At each opportunity, reserve both receivers together if there is room. Process every pair that was accepted and count the other opportunities. The admission schedule provides four opportunities per second. The experiment measures the accepted rate and end-to-end latency separately.

## Keep the live pipeline fixed

- Use the two previously qualified Pluto+ radios through ordinary PyADI and IIO. Verify USB identities, firmware, receive scan elements, and static RF readbacks before and after the suite. Each accepted pair requests a fresh receive buffer with 524,288 complex samples on each of two channels per radio. Preserve the existing radio, firmware, driver, and kernel buffer settings.
- Use the qualified promoted CPU renderer and the pinned eager FP32 paired checkpoint. Generate a job-local live YAML from RF readbacks and the existing antenna geometry. Verify the hashes of the promoted source, frozen inputs, checkpoint, and installed environment. Leave the original workspace and Pi inputs in place.
- Use four Pi 5 cores at nice +19, with the same Torch and Numba thread settings, in-process feature publication, and overlapping writers as the earlier live benchmark. Run one trial at a time. The causal PF uses the original seed, particle count, noise, and `dt=1` once per accepted pair. Skipped opportunities add neither an observation nor a prediction step. The test measures runtime for this sequence of observations. Irregular wall-clock spacing leaves deployment PF dynamics and bearing accuracy unvalidated.

## Admit pairs on an absolute schedule

1. Start a warmup epoch with the 250 ms schedule. Accept and process eight warmup pairs. Drain the warmup before starting the scored epoch.
2. Schedule 128 scored opportunities from a fresh monotonic epoch. For opportunity `i`, the due time is `epoch + i × 250 ms`. Its admission deadline is the next opportunity's due time. Classify every scheduled opportunity exactly once, even if the scheduler wakes late. An opportunity is **expired** if the current time reaches its deadline. Before the deadline it is **busy** if the pending credit is occupied, or **admitted** if the scheduler reserves the credit. The two receiver jobs are submitted only for an admitted opportunity.
3. Allow one pending pair and one processing pair. A reservation occupies the pending credit through capture and while the pair waits to be claimed. At handoff, the processing pair takes ownership and returns the pending credit. It retains ownership through the model, PF estimate, and both archive writer futures. The processing sequence uses contiguous indices shared by both receivers and the archive.
4. During scoring, check the pending pair when processing attempts to claim it. Reject the entire pair if it has waited at least 250 ms since both IQ snapshots became ready. Count this separately from opportunities skipped before any transfer. This threshold measures host queue wait. Both radios already transferred IQ for such a pair. A stale pair produces no forward, PF step, or archive row.
5. Close scored admission 32 seconds after the epoch. Drain admitted pairs under the run's timeout. Include their completed inference and archive work, even when they finish after the admission window. A timeout or failed receive, writer, model, or PF call fails the trial. An incomplete receive pair contributes no forward, PF step, or archive row. Retain failed attempts and their partial traces alongside the completed trials.

## Record the work

- Alternate recording on and off for five trials per mode. Save the run order, process exits, warmup and scored opportunities, dual receiver call and ownership events, per-pair stage timings, and host samples. Check the actual receiver calls against the admissions. Compare recorded event order with monotonic timestamp intervals for each reservation, handoff, and release.
- For each accepted pair, require two fresh IQ arrays, a feature publication from each receiver, one actual FP32 forward, finite normalized likelihoods from both heads, and one finite PF estimate. In recording-on trials, close and reopen the original-format archive. Compare both receivers' written IQ hashes to the live rows and distinguish unused archive capacity from written rows. In recording-off trials, check for absent archives and use an untimed tripwire audit to detect access to archive setup or the store.
- Where the recorded evidence permits, replay the same admitted observations in their original sequence. Compare the promoted and qualified reference renderer, model, and PF outputs. Count all same-input windows used in the comparison, including warmup where needed for PF state.
- Keep USB instrumentation out of the scored timing trials. Observe USB transfer data lengths in separately instrumented live audits if the available interface exposes them. Record radio identities and the audit interval, and verify coverage through completion and shutdown. Logical CS16 input is 8 MiB per accepted pair. Measured data lengths can include protocol transfers and any discarded or prefetched data. USB link overhead and link occupancy require bus-level measurements.

## Measure deadline, rate, and resource use

Use the 32-second opportunity window as the accepted-rate denominator. Show the completed rate and estimate cadence separately from accepted rate. Include the drain in total batch time. Report both 250 ms and 500 ms estimate deadlines against all scored opportunities and against the admitted pairs. Report timing p50, p95, and maximum across completed scored pairs, and the spread across the five trials per mode.

| Metric | Interval or calculation |
|---|---|
| Rejected opportunity fraction | Busy or expired count divided by 128 |
| Accepted rate | Admitted scored pairs divided by 32 seconds |
| Estimate cadence | Estimate intervals divided by first-to-last scored estimate time |
| Scheduled latency | Due time to completed PF estimate |
| Dispatch latency | Pair dispatch to completed PF estimate |
| Admission delay | Due time to the admission decision |
| Acquisition service | Dispatch to readiness of both prepared IQ snapshots |
| Pending queue wait | Both IQ snapshots ready to claim by processing |
| Processing service | Pair claim to release after PF and both writers |
| Host refill age and skew | Older host refill return to estimate, and the gap between host returns |
| Drain | End of scored admission to final processing release, floored at zero |

Keep CPU use, peak RSS, clock, temperature, and throttle flags with each trial. Compare admission and timing outcomes with the earlier paced 2 Hz run as context. The two schedules can select different IQ observations, so a performance comparison has no matching-input live control. Host refill timestamps do not measure RF sample age, receiver alignment, or hardware sample loss. [Earlier live timing results](../pi_live_dual_usb/review/live_verification.json)
