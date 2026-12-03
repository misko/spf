#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "$0")/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19
test -z "${LD_PRELOAD:-}${SPF_USB_AUDIT_LOG:-}"

label=$1
shift
[[ "$label" =~ ^memory_[a-z0-9_]+$ ]]
command=(taskset -c 0-3 "$python" -B -u "$job/cpu/discriminate_memory.py"
    --handoff-runner "$handoff_job/runner/run.py" --armed-runner "$armed_job/runner/run.py"
    --runner "$buffer_job/probes/live.py" --decoder "$buffer_job/decoder/__init__.py"
    --snapshot "$job/cpu/snapshot.py" --bundle "$bundle" --source "$source_tree"
    --out "$job/results/$label" "$@")

exec 8>>"$job/capture.lock"
flock -n 8
set -o noclobber
sha256sum cpu/{discriminate_memory.py,diagnose_memory.py,snapshot.py} pi/discriminate_memory.sh > "raw/$label.runner.sha256"
{
    printf '%q ' "${command[@]}"
    printf '\n'
} > "results/$label.command.txt"
status=0
"$python" -B "$handoff_job/probes/watch_job.py" --timespan 300 \
    --monitor "results/$label.monitor.tsv" --log "results/$label.log" -- \
    "${command[@]}" || status=$?
printf 'exit_status=%s\n' "$status" > "results/$label.status.txt"
exit "$status"
