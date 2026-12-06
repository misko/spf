#!/usr/bin/env bash
set -euo pipefail
job="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$job"
test "$(ps -p "$$" -o ni= | xargs)" = 19
exec 9>"$job/suite.lock"
flock -n 9
set -o noclobber
printf 'launched_utc\tname\trecord\texit_status\tcompleted_utc\n' > results/trial_order.tsv
for repeat in 01 02 03 04 05; do
    for record in on off; do
        label="trial_${repeat}_${record}"
        started=$(date -u -Is)
        status=0
        bash probes/run_case.sh "$label" trial "$record" || status=$?
        printf '%s\t%s\t%s\t%s\t%s\n' "$started" "$label" "$record" "$status" \
            "$(date -u -Is)" >> results/trial_order.tsv
        if ((status != 0)); then exit "$status"; fi
    done
done
