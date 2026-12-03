#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "$0")/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19

prior=$(realpath "$job/../2026_12_02_collector_soak.bCryah")
control=$(realpath "$job/../2026_12_02_oneblock_4hz.aDggj4")
exec 9<"$control/capture.lock"
flock -n 9
exec 6<"$prior/capture.lock"
flock -n 6
set -o noclobber

verify_prior_inputs() {
    local phase=$1
    (cd "$prior" && sha256sum -c raw/live_collector_owned_iq_soak.runner.sha256) > "raw/soak_runner_$phase.txt" || return
    (cd "$control" && sha256sum -c raw/live_qualification_trim_quiet.runner.sha256) > "raw/control_runner_$phase.txt" || return
    for input in runner/{run,run_capacity3,run_trim,run_collector}.py cpu/{snapshot,collector}.py \
        collector/run_live.py pi/{env,phase,restore_depth}.sh pi/{verify_depth,compare_radio_state,preservation}.py; do
        cmp -- "$input" "$prior/$input" || return
    done
}

announce() {
    local stamp
    stamp=$(date -u --iso-8601=seconds)
    printf '%s\t%s\n' "$stamp" "$*"
    printf '%s\t%s\n' "$stamp" "$*" >&7 || :
}

announce preflight_started
date --iso-8601=seconds > results/live_preflight_start.txt
verify_prior_inputs before
bash pi/phase.sh before
cmp results/depth_before.json "$prior/results/depth_after.json"
cmp raw/usb_devices_before.json "$prior/raw/usb_devices_after.json"
cmp raw/queue_1.8.5_before.txt "$prior/raw/queue_1.8.5_after.txt"
cmp raw/queue_3.4.5_before.txt "$prior/raw/queue_3.4.5_after.txt"
"$python" -B pi/compare_radio_state.py results/depth_before.jsonl "$prior/results/depth_after.jsonl" \
    > results/radio_state_matches_control.json
cmp results/preservation_before.json "$prior/results/preservation_before.json"
date --iso-8601=seconds > results/live_scoring_start.txt

status=0
while IFS=$'\t' read -r round mode label; do
    mv -- "$job/caches" "$job/caches_before_$label"
    cp -a -- "$job/cache_seed" "$job/caches"
    announce runner_started "$label"
    ONEBLOCK_RUNNER="$job/runner/run_gc_freeze.py" bash pi/case.sh "$label" pf 7200 8 plain \
        --snapshot-mode inference --gc-mode "$mode" 7>&- || status=$?
    printf '%s\t%s\t%s\t%s\n' "$round" "$mode" "$label" "$status" >&8
    announce runner_exited "$label" "$status"
    if (( status != 0 )); then
        break
    fi
done < pi/schedule.tsv 8> results/live_schedule.tsv
date --iso-8601=seconds > results/live_scoring_finished.txt

restore_status=0
if (( status != 0 )); then
    bash pi/restore_depth.sh || restore_status=$?
fi
postflight_status=0
bash pi/phase.sh after || postflight_status=$?
control_status=0
verify_prior_inputs after || control_status=$?
cmp raw/control_runner_{before,after}.txt || control_status=$?
cmp raw/soak_runner_{before,after}.txt || control_status=$?
printf 'benchmark_exit_status=%s\nrestoration_exit_status=%s\npostflight_exit_status=%s\ncontrol_exit_status=%s\n' \
    "$status" "$restore_status" "$postflight_status" "$control_status" > results/live_driver.status.txt
if (( status != 0 || restore_status != 0 || postflight_status != 0 || control_status != 0 )); then
    exit 1
fi
