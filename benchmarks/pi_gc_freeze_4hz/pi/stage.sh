#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$job"
test "$(ps -p "$$" -o ni= | xargs)" = 19

prior=$(realpath "$job/../2026_12_02_collector_soak.bCryah")
control=$(realpath "$job/../2026_12_02_oneblock_4hz.aDggj4")
prior_manifest=raw/live_collector_owned_iq_soak.runner.sha256
control_manifest=raw/live_qualification_trim_quiet.runner.sha256
(
    cd "$prior"
    printf '%s  %s\n' f1c02a190f4e37e3e44fae319ba2487d7cb019738db981a3970430dc27750917 "$prior_manifest" | sha256sum -c
    sha256sum -c "$prior_manifest"
)
(
    cd "$control"
    printf '%s  %s\n' 4ee88f1b6359ff6aecfbcb32d3c7642267c5e700e85a3c566595bc217ee5bbcf "$control_manifest" | sha256sum -c
    sha256sum -c "$control_manifest"
)

mkdir -p -- cpu collector runner cache_seed
cp -p -- "$prior"/runner/{run,run_capacity3,run_trim,run_collector}.py runner/
cp -p -- "$prior"/cpu/{snapshot,collector}.py cpu/
cp -p -- "$prior"/collector/run_live.py collector/
cp -p -- "$prior"/pi/{case,env,phase,restore_depth}.sh pi/
cp -p -- "$prior"/pi/{verify_depth,compare_radio_state,preservation}.py pi/
cp -a -- "$prior/caches/." cache_seed/
patch --batch --forward --fuzz=0 --no-backup-if-mismatch -p0 < pi/allow_gc_freeze.patch
