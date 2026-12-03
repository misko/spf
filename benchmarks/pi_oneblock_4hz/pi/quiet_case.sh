#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "$0")/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19

label=live_qualification_trim_quiet
status=0
ONEBLOCK_RUNNER="$job/runner/run_trim.py" bash pi/case.sh "$label" pf 7200 8 plain \
    --snapshot-mode inference || status=$?

postflight_status=0
bash pi/phase.sh after || postflight_status=$?
(set -o noclobber; printf 'benchmark_exit_status=%s\npostflight_exit_status=%s\n' \
    "$status" "$postflight_status" > "results/$label.driver.status.txt")
if (( status != 0 )); then
    exit "$status"
fi
exit "$postflight_status"
