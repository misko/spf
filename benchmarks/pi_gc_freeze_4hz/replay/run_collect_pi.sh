#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(cd -- "$(dirname -- "$0")" && pwd)
test "$(hostname -s)" = pispf01
test "$(ps -p "$$" -o ni= | xargs)" = 19
test -z "${LD_PRELOAD:-}${SPF_USB_AUDIT_LOG:-}"

source_tree=/home/pi/spf-benchmark/2026_11_29_dsp_promotion/promoted
bundle=/home/pi/spf-benchmark/2026_11_28_fp32_paired_100k
python=/home/pi/spf-virtualenv/bin/python
export PYTHONPATH="$source_tree" PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export MPLCONFIGDIR="$job/cache/mpl" NUMBA_CACHE_DIR="$job/cache/numba"
export XDG_CACHE_HOME="$job/cache/xdg" TMPDIR="$job/scratch"
export NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p -- "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR"
mkdir -m 700 -- "$job/results"

protected() {
    sha256sum "$bundle"/{input/capture.yaml,model/config.yml,model/checkpoint_e1_s100000.pth,reference/native.json,reference/native.npz}
    stat -c '%n %s %b %i %y' "$bundle/input/capture.zarr/data.mdb"
    for root in "$source_tree" /home/pi/spf/{spf,model_configs} /home/pi/spf-virtualenv; do
        printf '%s\n' "$root"
        find "$root" -type f -printf '%P\t%s\t%T@\n' | LC_ALL=C sort | sha256sum
    done
}
protected > "$job/results/protected_before.txt"
status=0
timeout --kill-after=10s 180s taskset -c 0-3 "$python" -B -u "$job/run_collect_only.py" \
    --freeze-command "$1" --out "$job/results/freeze" > "$job/results/collect_only.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$job/results/collect_only.status"
protected > "$job/results/protected_after.txt"
cmp "$job/results/protected_before.txt" "$job/results/protected_after.txt"
exit "$status"
