#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "$0")/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19

phase=$1
case "$phase" in before|after) ;; *) exit 2 ;; esac
exec 8>>"$job/capture.lock"
flock -n 8
set -o noclobber

if [[ "$phase" == before ]]; then
    cp --no-clobber "$handoff_job"/probes/{discover_radios.py,host_snapshot.sh,preservation.py} probes/
    (cd "$handoff_job" && sha256sum -c raw/scored_runner.sha256) > raw/prior_runner_hashes_before.txt
fi
bash probes/host_snapshot.sh > "results/host_${phase}.txt"
timeout 15s "$python" -B probes/discover_radios.py "$phase"
cmp probes/radio_bindings.json "$handoff_job/probes/radio_bindings.json"
for uri in 1.8.5 3.4.5; do
    timeout 20s iio_info -u "usb:$uri" > "raw/iio_${uri}_${phase}.txt" 2>&1
    timeout 15s iio_attr -u "usb:$uri" -B cf-ad9361-lpc data_available > "raw/queue_${uri}_${phase}.txt" 2>&1
done

depth="results/depth_${phase}"
PYTHONPATH="$job:$buffer_job:$source_tree" "$python" -B "$handoff_job/probes/watch_job.py" --timespan 105 \
    --monitor "$depth.monitor.tsv" --log "$depth.log" -- \
    taskset -c 0-3 "$python" -B -u "$buffer_job/probes/capture.py" --mode cadence_queue \
    --arm persistent_direct --ticks 6 --out "$depth.jsonl" --bindings probes/radio_bindings.json \
    --capture-config "$bundle/input/capture.yaml"
"$python" -B pi/verify_depth.py "$depth.jsonl" > "$depth.json"
PYTHONPATH="$job/probes:$PYTHONPATH" timeout --kill-after=5s 300s "$python" -B -m pi.preservation \
    "$phase" "$buffer_job" "$armed_job" "$handoff_job" "$source_tree" > "results/preservation_${phase}.json"

if [[ "$phase" == after ]]; then
    (cd "$handoff_job" && sha256sum -c raw/scored_runner.sha256) > raw/prior_runner_hashes_after.txt
    cmp raw/prior_runner_hashes_{before,after}.txt
    cmp raw/usb_devices_{before,after}.json
    cmp results/depth_{before,after}.json
    "$python" -B pi/compare_radio_state.py results/depth_{before,after}.jsonl > results/radio_state_restored.json
    for uri in 1.8.5 3.4.5; do
        cmp "raw/queue_${uri}_before.txt" "raw/queue_${uri}_after.txt"
    done
fi
