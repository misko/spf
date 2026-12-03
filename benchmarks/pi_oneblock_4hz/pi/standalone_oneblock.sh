#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "$0")/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19
test -z "${LD_PRELOAD:-}${SPF_USB_AUDIT_LOG:-}"
test -s results/depth_before.json
test -s results/preservation_before.json

label=standalone_oneblock
export PYTHONPATH="$job:$buffer_job/probes:$buffer_job:$source_tree"
exec 8>>"$job/capture.lock"
flock -n 8
set -o noclobber
sha256sum -c raw/usb_observer.sha256
sha256sum pi/standalone_oneblock.{py,sh} "$buffer_job/probes/capture.py" > "raw/$label.runner.sha256"
status=0
"$python" -B "$handoff_job/probes/watch_job.py" --timespan 120 \
    --monitor "results/$label.monitor.tsv" --log "results/$label.log" -- \
    taskset -c 0-3 env "SPF_USB_AUDIT_LOG=$job/raw/$label.usb.tsv" \
    /lib/ld-linux-aarch64.so.1 --preload "$job/probes/usb_observer.so" "$python" -B -u pi/standalone_oneblock.py \
    --mode freshness --arm persistent_direct --ticks 3 --out "results/$label.jsonl" \
    --bindings probes/radio_bindings.json --capture-config "$bundle/input/capture.yaml" || status=$?
printf 'exit_status=%s\n' "$status" > "results/$label.status.txt"
exit "$status"
