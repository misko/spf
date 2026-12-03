#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$job"
test "$(hostname -s)" = pispf01
test "$(ps -p "$$" -o ni= | xargs)" = 19
test -z "${LD_PRELOAD:-}${SPF_USB_AUDIT_LOG:-}"
base=/home/pi/spf-benchmark
bundle="$base/2026_11_28_fp32_paired_100k"
promotion="$base/2026_11_29_dsp_promotion"
qualified="$base/2026_11_29_no_record/runner"
admission="$base/2026_12_02_buffer_4hz.Tj6qxM/probes"
handoff="$base/2026_12_02_handoff_4hz.pIwrd4/runner/run.py"
previous_replay="$base/2026_12_02_collector_ab.Nhs79U/replay/run.py"
gc_job="$base/2026_12_03_gc_freeze_4hz.x8kbdp"
python=/home/pi/spf-virtualenv/bin/python

export PYTHONDONTWRITEBYTECODE=1 GIT_OPTIONAL_LOCKS=0
export MPLCONFIGDIR="$job/cache/mpl" NUMBA_CACHE_DIR="$job/cache/numba"
export XDG_CACHE_HOME="$job/cache/xdg" TMPDIR="$job/scratch"
export NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p -- "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR" "$XDG_CACHE_HOME" "$TMPDIR"
mkdir -m 700 -- "$job/results"
exec 9>"$job/replay.lock"
flock -n 9
set -o noclobber

protected() {
    sha256sum "$bundle"/{input/capture.yaml,model/config.yml,model/checkpoint_e1_s100000.pth,reference/native.json,reference/native.npz}
    sha256sum "$previous_replay" "$admission"/{live,admission,queue_adapter}.py "$handoff" \
        "$qualified"/{replay,io_overlap_run_live}.py "$gc_job"/cpu/{collector,snapshot}.py \
        "$gc_job"/runner/{run_trim,run_gc_freeze}.py "$(readlink -f "$python")"
    stat -c '%n %s %b %i %y' "$bundle/input/capture.zarr/data.mdb"
    for root in "$promotion"/{baseline,promoted} /home/pi/spf/spf /home/pi/spf/model_configs /home/pi/spf-virtualenv; do
        printf '%s\n' "$root"
        find "$root" -type f -printf '%P\t%s\t%T@\n' | LC_ALL=C sort | sha256sum
    done
    git -C /home/pi/spf rev-parse HEAD
    git -C /home/pi/spf status --short
}

protected > results/protected_before.txt
uptime > results/host_before.txt
nproc >> results/host_before.txt
set +o noclobber
for case in original stock freeze; do
    tree="$promotion/promoted"
    if [[ "$case" == original ]]; then tree="$promotion/baseline"; fi
    command=(taskset -c 0-3 "$python" -B -u "$job/run_recorded.py" --case "$case" \
        --replay "$previous_replay" --bundle "$bundle" --source "$tree" \
        --admission "$admission" --qualified "$qualified" --handoff "$handoff" \
        --snapshot "$gc_job/cpu/snapshot.py" --collector "$gc_job/cpu/collector.py" \
        --trim "$gc_job/runner/run_trim.py" --gc-adapter "$gc_job/runner/run_gc_freeze.py" \
        --out "$job/results/$case")
    printf '%q ' "${command[@]}" > "results/$case.command.txt"
    printf '\n' >> "results/$case.command.txt"
    status=0
    PYTHONPATH="$tree" timeout --kill-after=10s 180s "${command[@]}" > "results/$case.log" 2>&1 || status=$?
    printf '%s\n' "$status" > "results/$case.status"
    if [[ "$status" != 0 ]]; then break; fi
done
protected > results/protected_after.txt
cmp results/protected_before.txt results/protected_after.txt
exit "$status"
