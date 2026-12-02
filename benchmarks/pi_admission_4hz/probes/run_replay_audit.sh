#!/usr/bin/env bash
set -euo pipefail
job="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$job"
test "$(ps -p "$$" -o ni= | xargs)" = 19
python=/home/pi/spf-virtualenv/bin/python
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$job/caches/mpl" NUMBA_CACHE_DIR="$job/caches/numba"
export XDG_CACHE_HOME="$job/caches/xdg" TMPDIR="$job/scratch"
export NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec 8>"$job/capture.lock"
flock -n 8
set -o noclobber
if [[ ! -f replay_input/reference/native.npz ]]; then
    "$python" -B probes/replay_audit.py prepare
fi
for arm in baseline promoted; do
    export PYTHONPATH="$job/../2026_11_29_dsp_promotion/$arm"
    label="archived_live_$arm"
    status=0
    "$python" -B probes/watch_job.py --timespan 180 \
        --monitor "results/$label.monitor.tsv" --log "results/$label.log" -- \
        taskset -c 0-3 "$python" -B -u probes/replay_audit.py "$arm" || status=$?
    printf 'exit_status=%s\n' "$status" > "results/$label.status.txt"
    test "$status" = 0
done
"$python" -B probes/replay_audit.py compare
cp replay_input/reference/native.{json,npz} raw/
