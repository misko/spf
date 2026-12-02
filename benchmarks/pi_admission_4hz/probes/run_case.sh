#!/usr/bin/env bash
set -euo pipefail
job="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$job"
test "$(ps -p "$$" -o ni= | xargs)" = 19
test -z "${LD_PRELOAD:-}${SPF_USB_AUDIT_LOG:-}"
label="$1"
mode="$2"
record="$3"
[[ "$label" =~ ^[a-z0-9_]+$ ]]
exec 8>"$job/capture.lock"
flock -n 8

bundle="$job/../2026_11_28_fp32_paired_100k"
promoted="$job/../2026_11_29_dsp_promotion/promoted"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$promoted"
export MPLCONFIGDIR="$job/caches/mpl" NUMBA_CACHE_DIR="$job/caches/numba"
export XDG_CACHE_HOME="$job/caches/xdg" TMPDIR="$job/scratch"
export NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p -- "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR"
python=/home/pi/spf-virtualenv/bin/python
runner=("$python")
options=(--ticks 128 --warmup 8)
case "$mode" in
    describe) options+=(--describe) ;;
    byte_audit)
        options=(--ticks 16 --warmup 8 --audit-features)
        runner=(env "SPF_USB_AUDIT_LOG=$job/raw/$label.usb.tsv"
            /lib/ld-linux-aarch64.so.1 --preload "$job/probes/usb_bytes.so" "$python")
        ;;
    trial) ;;
    *) exit 2 ;;
esac
case "$record" in on) options+=(--record) ;; off) ;; *) exit 2 ;; esac

status=0
"$python" -B probes/watch_job.py --timespan 180 \
    --monitor "results/$label.monitor.tsv" --log "results/$label.log" -- \
    taskset -c 0-3 "${runner[@]}" -B -u probes/live.py \
    --bundle "$bundle" --source "$promoted" --bindings "$job/probes/radio_bindings.json" \
    --out "results/$label" "${options[@]}" || status=$?
(set -o noclobber; printf 'exit_status=%s\n' "$status" > "results/$label.status.txt")
exit "$status"
