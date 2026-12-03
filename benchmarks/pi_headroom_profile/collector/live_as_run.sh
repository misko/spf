#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "$0")/../pi/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19

control=$(realpath "$job/../2026_12_02_oneblock_4hz.aDggj4")
exec 9<>"$control/capture.lock"
flock -n 9
set -o noclobber

date --iso-8601=seconds > results/live_preflight_start.txt
(cd "$control" && sha256sum -c raw/live_qualification_trim_quiet.runner.sha256) > raw/control_runner_before.txt
for input in runner/{run,run_capacity3,run_trim,run_collector}.py cpu/{snapshot,collector}.py \
    pi/{env,phase,restore_depth}.sh pi/{verify_depth,compare_radio_state,preservation}.py; do
    cmp -- "$input" "$control/$input"
done
printf '%s  %s\n' 8cdad708d862e97ebf0675c167d9904472dfca2e55d04d2f5a2f9e27104730f4 cpu/collector.py \
    | sha256sum -c > raw/collector_identity.txt
bash pi/phase.sh before
cmp results/depth_before.json "$control/results/depth_after.json"
cmp raw/usb_devices_before.json "$control/raw/usb_devices_after.json"
cmp raw/queue_1.8.5_before.txt "$control/raw/queue_1.8.5_after.txt"
cmp raw/queue_3.4.5_before.txt "$control/raw/queue_3.4.5_after.txt"
"$python" -B pi/compare_radio_state.py results/depth_before.jsonl "$control/results/depth_after.jsonl" \
    > results/radio_state_matches_control.json
cmp results/preservation_before.json "$control/results/preservation_before.json"
date --iso-8601=seconds > results/live_scoring_start.txt

status=0
while IFS=$'\t' read -r round mode label; do
    if ONEBLOCK_RUNNER="$job/collector/run_live.py" bash pi/case.sh "$label" pf 7200 8 plain \
        --snapshot-mode inference --collector-mode "$mode"; then
        printf '%s\t%s\t%s\t0\n' "$round" "$mode" "$label"
    else
        status=$?
        printf '%s\t%s\t%s\t%s\n' "$round" "$mode" "$label" "$status"
        break
    fi
done < collector/schedule.tsv > results/live_schedule.tsv
date --iso-8601=seconds > results/live_scoring_finished.txt

restore_status=0
if (( status != 0 )); then
    bash pi/restore_depth.sh || restore_status=$?
fi
postflight_status=0
bash pi/phase.sh after || postflight_status=$?
control_status=0
(cd "$control" && sha256sum -c raw/live_qualification_trim_quiet.runner.sha256) \
    > raw/control_runner_after.txt || control_status=$?
cmp raw/control_runner_{before,after}.txt || control_status=$?
printf 'benchmark_exit_status=%s\nrestoration_exit_status=%s\npostflight_exit_status=%s\ncontrol_exit_status=%s\n' \
    "$status" "$restore_status" "$postflight_status" "$control_status" > results/live_driver.status.txt
if (( status != 0 || restore_status != 0 || postflight_status != 0 || control_status != 0 )); then
    exit 1
fi
