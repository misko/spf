#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 4 ]]; then
    printf 'Usage: %s BUNDLE SPF_SOURCE BINDINGS NEW_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi

benchmarks=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
bundle=$(realpath -e -- "$1")
source_tree=$(realpath -e -- "$2")
bindings=$(realpath -e -- "$3")
python=$(realpath -se -- "$(command -v "${SPF_PYTHON:-python3}")")
admission="$benchmarks/pi_admission_4hz/probes"
buffer="$benchmarks/pi_buffer_4hz"
oneblock="$benchmarks/pi_oneblock_4hz"
watchdog="$benchmarks/pi_handoff_4hz/probes/watch_job.py"

if [[ -n ${LD_PRELOAD:-}${SPF_USB_AUDIT_LOG:-} ]]; then
    printf 'Run with LD_PRELOAD and SPF_USB_AUDIT_LOG unset.\n' >&2
    exit 2
fi
for path in "$bundle"/{input/capture.yaml,model/config.yml,model/checkpoint_e1_s100000.pth,reference/native.json} \
    "$source_tree/spf/__init__.py" "$bindings"; do
    if [[ ! -r $path ]]; then
        printf 'Missing input %s\n' "$path" >&2
        exit 2
    fi
done
"$python" -B -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else "Python 3.11 or newer required")'
if [[ -n ${SPF_CACHE_SEED:-} ]]; then
    SPF_CACHE_SEED=$(realpath -e -- "$SPF_CACHE_SEED")
    test -d "$SPF_CACHE_SEED"
fi

mkdir -- "$4"
job=$(realpath -e -- "$4")
mkdir -- "$job"/{runner,cpu,collector,results,scratch}
cp -- "$oneblock"/runner/{run,run_capacity3,run_collector,run_trim}.py "$job/runner/"
cp -- "$oneblock"/cpu/{snapshot,collector}.py "$job/cpu/"
cp -- "$benchmarks/pi_headroom_profile/collector/run_live.py" "$job/collector/"
cp -- "$benchmarks/pi_gc_freeze_4hz/runner/run_gc_freeze.py" "$job/runner/"

export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0 TMPDIR="$job/scratch"
export NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

set_cache() {
    local cache="$job/caches_$1"
    mkdir -- "$cache" || return
    if [[ -n ${SPF_CACHE_SEED:-} ]]; then
        cp -a -- "$SPF_CACHE_SEED/." "$cache/" || return
    fi
    export MPLCONFIGDIR="$cache/mpl" NUMBA_CACHE_DIR="$cache/numba" XDG_CACHE_HOME="$cache/xdg"
    mkdir -p -- "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME"
}

watch() {
    local label=$1 time_limit=$2
    shift 2
    nice -n 19 "$python" -B "$watchdog" --timespan "$time_limit" \
        --monitor "$job/results/$label.monitor.tsv" --log "$job/results/$label.log" -- \
        taskset -c 0-3 "$python" -B -u "$@"
}

verify_depth() {
    local label="depth_$1"
    set_cache "$label" || return
    PYTHONPATH="$buffer:$admission:$source_tree" watch "$label" 105 "$buffer/live/capture.py" \
        --mode cadence_queue --arm persistent_direct --ticks 6 --out "$job/results/$label.jsonl" \
        --bindings "$bindings" --capture-config "$bundle/input/capture.yaml" || return
    "$python" -B "$oneblock/pi/verify_depth.py" "$job/results/$label.jsonl" > "$job/results/$label.json"
}

verify_depth before
export PYTHONPATH="$job:$source_tree"
status=0
while IFS=$'\t' read -r round mode label; do
    set_cache "$label"
    watch "$label" 1990 "$job/runner/run_gc_freeze.py" \
        --handoff-runner "$benchmarks/pi_handoff_4hz/runner/run.py" \
        --armed-runner "$benchmarks/pi_armed_4hz/runner/run.py" \
        --runner "$admission/live.py" --decoder "$buffer/decoder/__init__.py" \
        --mode pf --bundle "$bundle" --source "$source_tree" --bindings "$bindings" \
        --out "$job/results/$label" --restore-kernel-buffers 4 --ticks 7200 --warmup 8 \
        --snapshot-mode inference --gc-mode "$mode" || status=$?
    printf '%s\t%s\t%s\t%s\n' "$round" "$mode" "$label" "$status"
    if (( status != 0 )); then
        break
    fi
done < "$benchmarks/pi_gc_freeze_4hz/pi/schedule.tsv" > "$job/results/live_schedule.tsv"

verify_depth after
cmp -- "$job/results/depth_before.json" "$job/results/depth_after.json"
exit "$status"
