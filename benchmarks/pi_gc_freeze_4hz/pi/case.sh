#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "$0")/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19
test -z "${LD_PRELOAD:-}${SPF_USB_AUDIT_LOG:-}"
test -s results/depth_before.json

label=$1 mode=$2 ticks=$3 warmup=$4 usb=$5
shift 5
[[ "$label" =~ ^[a-z0-9_]+$ ]]
runner_path=${ONEBLOCK_RUNNER:-"$job/runner/run.py"}
case "$runner_path" in
    "$job/runner/run.py"|"$job/runner/run_capacity3.py"|"$job/runner/run_collector.py"|"$job/runner/run_trim.py"|\
    "$job/collector/run_live.py"|"$job/runner/run_gc_freeze.py") ;;
    *) exit 2 ;;
esac

interpreter=("$python")
case "$usb" in
    plain) ;;
    traced)
        sha256sum -c raw/usb_observer.sha256
        interpreter=(env "SPF_USB_AUDIT_LOG=$job/raw/$label.usb.tsv"
            /lib/ld-linux-aarch64.so.1 --preload "$job/probes/usb_observer.so" "$python")
        ;;
    *) exit 2 ;;
esac

watchdog=$(( 190 + ticks / 4 ))
for option in "$@"; do
    if [[ "$option" == --record ]]; then
        watchdog=$(( watchdog + ticks / 5 ))
    fi
done

command=(taskset -c 0-3 "${interpreter[@]}" -B -u "$runner_path"
    --handoff-runner "$handoff_job/runner/run.py" --armed-runner "$armed_job/runner/run.py"
    --runner "$buffer_job/probes/live.py" --decoder "$buffer_job/decoder/__init__.py"
    --mode "$mode" --bundle "$bundle" --source "$source_tree"
    --bindings "$job/probes/radio_bindings.json" --out "$job/results/$label"
    --restore-kernel-buffers 4 --ticks "$ticks" --warmup "$warmup" "$@")

exec 8>>"$job/capture.lock"
flock -n 8
set -o noclobber
inputs=(runner/*.py pi/*.sh cpu/snapshot.py)
if [[ "$runner_path" == "$job/runner/run_collector.py" || "$runner_path" == "$job/collector/run_live.py" ||
    "$runner_path" == "$job/runner/run_gc_freeze.py" ]]; then
    inputs+=(cpu/collector.py)
fi
if [[ "$runner_path" == "$job/collector/run_live.py" ]]; then
    inputs+=(collector/run_live.py collector/schedule.tsv collector/live.sh)
elif [[ "$runner_path" == "$job/runner/run_gc_freeze.py" ]]; then
    inputs+=(collector/run_live.py pi/schedule.tsv pi/allow_gc_freeze.patch)
fi
sha256sum "${inputs[@]}" > "raw/$label.runner.sha256"
{
    printf '%q ' "${command[@]}"
    printf '\n'
} > "results/$label.command.txt"

status=0
"$python" -B "$handoff_job/probes/watch_job.py" --timespan "$watchdog" \
    --monitor "results/$label.monitor.tsv" --log "results/$label.log" -- \
    "${command[@]}" || status=$?
printf 'exit_status=%s\n' "$status" > "results/$label.status.txt"
exit "$status"
