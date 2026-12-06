#!/usr/bin/env bash
set -euo pipefail
umask 077
job=$(cd -- "$(dirname -- "$0")/.." && pwd)
cd -- "$job"
test "$(ps -p "$$" -o ni= | xargs)" = 19
set -o noclobber
trap '' PIPE

status=0
bash pi/run.sh 7>&1 > results/supervisor.log 2>&1 || status=$?
printf 'exit_status=%s\n' "$status" > results/supervisor.status.txt
find raw results probes -type f -print0 | sort -z | xargs -0 sha256sum > evidence.sha256
printf '%s\tsupervisor_exited\t%s\n' "$(date -u --iso-8601=seconds)" "$status" || :
exit "$status"
