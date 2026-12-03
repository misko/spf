#!/usr/bin/env bash
set -euo pipefail
umask 077

job=$(cd -- "$(dirname -- "$0")" && pwd)
cd -- "$job"
test "$(hostname -s)" = pispf01
test "$(ps -p "$$" -o ni= | xargs)" = 19
test -z "${LD_PRELOAD:-}${SPF_USB_AUDIT_LOG:-}"

bundle=/home/pi/spf-benchmark/2026_11_28_fp32_paired_100k
original=/home/pi/spf-benchmark/2026_12_03_recorded_parity.ApvJvD/results/original
qualified=/home/pi/spf-benchmark/2026_12_03_gc_freeze_4hz.x8kbdp
python=/home/pi/spf-virtualenv/bin/python
variant=${1:-replay}
case "$variant" in
    replay|loopback|hardware) ;;
    *) printf 'Unknown test %s\n' "$variant" >&2; exit 2 ;;
esac
label=${2:-$variant}
[[ "$label" =~ ^[a-z][a-z0-9_-]*$ ]]
out="$job/results/$label"
mkdir -p -- "$job/results" "$job/cache/mpl" "$job/cache/numba" "$job/cache/xdg" "$job/scratch"
mkdir -- "$out"
exec 9>"$job/test.lock"
flock -n 9

export PYTHONPATH="$job/source" PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$job/cache/mpl" NUMBA_CACHE_DIR="$job/cache/numba"
export XDG_CACHE_HOME="$job/cache/xdg" TMPDIR="$job/scratch"
export NUMBA_THREADING_LAYER=omp NUMBA_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

protected() {
    sha256sum "$bundle"/{input/capture.yaml,model/config.yml,model/checkpoint_e1_s100000.pth,reference/native.json,reference/native.npz} \
        "$original"/frames.jsonl "$(readlink -f "$python")"
    stat -c '%n %s %b %i %y' -- "$bundle/input/capture.zarr/data.mdb"
    for root in /home/pi/spf/spf /home/pi/spf/model_configs /home/pi/spf/data_collection/rpi5_inference /home/pi/spf-virtualenv; do
        printf '%s\n' "$root"
        find "$root" -type f -printf '%P\t%s\t%T@\n' | LC_ALL=C sort | sha256sum
    done
}

radio_state() {
    "$python" -B "$job/hardware_state.py" --depth \
        --qualified-config "$qualified/results/live_gc_freeze/live_capture.yaml" \
        --qualified-state "$qualified/results/live_gc_freeze/radio_before.json" "$@"
}

protected > "$out/protected-before.txt"
(
    cd -- "$job/source"
    find spf -name '*.py' -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum
) > "$out/source.txt"
"$python" -B - > "$out/host.json" <<'PY'
import importlib.metadata
import json
import os
import platform

print(json.dumps(dict(
    host=platform.node(), architecture=platform.machine(), python=platform.python_version(),
    nice=os.getpriority(os.PRIO_PROCESS, 0), cpu_affinity=sorted(os.sched_getaffinity(0)),
    packages={name: importlib.metadata.version(name) for name in ("numpy", "numba", "torch", "zarr")},
), indent=2))
PY

command=(taskset -c 0-3 "$python" -B -u)
if [[ "$variant" == replay ]]; then
    command+=(-m spf.pi_inference replay
        --archive "$bundle/input/capture.zarr" --capture-config "$bundle/input/capture.yaml" --frames 80 --audit)
elif [[ "$variant" == loopback ]]; then
    "$python" -B - "$bundle/input/capture.yaml" > "$out/radios.yaml" <<'PY'
import sys
import yaml

with open(sys.argv[1]) as stream:
    config = yaml.safe_load(stream)
for index, radio in enumerate(config["receivers"]):
    radio.pop("direct-usb")
    radio.update({"receiver-uri": f"pluto://usb:1.1.{index + 1}", "rx-transport": "iio",
                  "hardware-serial": f"loopback-r{index}", "firmware-version": "loopback-v0"})
print(yaml.safe_dump(config), end="")
PY
    command+=("$job/live_loopback.py" --archive "$bundle/input/capture.zarr" --radio-config "$out/radios.yaml"
        --fixture-pairs 17 --evidence "$out/transport.json" -- --frames 16 --heading-deg 0 --audit)
else
    exec 8<"$qualified/capture.lock"
    flock -n 8
    radio_state --output "$out/radio-before.json" --radio-config "$out/radios.yaml"
    command+=(-m spf.pi_inference live --radio-config "$out/radios.yaml" --frames 80 --heading-deg 0)
fi
command+=(--model-config "$bundle/model/config.yml" --checkpoint "$bundle/model/checkpoint_e1_s100000.pth"
    --output "$out/frames.jsonl" --diagnostics)
printf '%q ' "${command[@]}" > "$out/command.txt"
printf '\n' >> "$out/command.txt"
status=0
timeout --kill-after=10s 240s "${command[@]}" > "$out/stdout.log" 2> "$out/stderr.log" || status=$?
printf '%s\n' "$status" > "$out/status.txt"
if [[ "$variant" == loopback && "$status" == 0 ]]; then
    "$python" -B "$job/loopback_archive.py" --archive "$bundle/input/capture.zarr" --live-frames "$out/frames.jsonl" \
        --transport "$out/transport.json" --out "$out/matched.zarr" > "$out/matched-build.log" 2>&1
    match=(taskset -c 0-3 "$python" -B -u -m spf.pi_inference replay
        --archive "$out/matched.zarr" --capture-config "$out/radios.yaml" --frames 16 --audit --diagnostics
        --model-config "$bundle/model/config.yml" --checkpoint "$bundle/model/checkpoint_e1_s100000.pth"
        --output "$out/matched.jsonl")
    printf '%q ' "${match[@]}" > "$out/matched-command.txt"
    printf '\n' >> "$out/matched-command.txt"
    timeout --kill-after=10s 240s "${match[@]}" > "$out/matched-stdout.log" 2> "$out/matched-stderr.log" || status=$?
    printf '%s\n' "$status" > "$out/matched-status.txt"
fi
if [[ "$variant" == hardware ]]; then
    radio_state --output "$out/radio-after.json"
fi
protected > "$out/protected-after.txt"
cmp -- "$out/protected-before.txt" "$out/protected-after.txt"
exit "$status"
