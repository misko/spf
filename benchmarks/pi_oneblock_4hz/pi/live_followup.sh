#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19

case "$1" in
    freshness)
        bash pi/case.sh live_audit_inference_01 pf 42 8 traced \
            --snapshot-mode inference --stalls 8,25 --stall-ticks 8 --audit-queues
        ;;
    replay)
        bash replay/candidate_case.sh replay_inference_4 4 inference 64 8
        bash replay/candidate_case.sh replay_inference_5 5 inference 64 8
        bash replay/candidate_case.sh replay_record_4 4 owned 64 8 --record
        ;;
    recording)
        ONEBLOCK_RUNNER="$job/runner/run_capacity3.py" bash pi/case.sh live_record_smoke pf 64 8 plain \
            --snapshot-mode owned --record
        ;;
    memory)
        bash pi/case.sh live_memory_capture_01 capture 480 8 plain
        ;;
    collector)
        ONEBLOCK_RUNNER="$job/runner/run_collector.py" bash pi/case.sh live_pf_collector_01 pf 64 8 plain \
            --snapshot-mode inference --collector-mode owned-iq --downstream-capacity 2
        bash replay/candidate_case.sh replay_collector_4 4 inference 16 8 --collector-module "$job/cpu/collector.py"
        ;;
    trim-short)
        ONEBLOCK_RUNNER="$job/runner/run_trim.py" bash pi/case.sh live_pf_trim_01 pf 512 8 plain --snapshot-mode inference
        ;;
    trim-long)
        ONEBLOCK_RUNNER="$job/runner/run_trim.py" bash pi/case.sh live_qualification_trim_off pf 7200 8 plain --snapshot-mode inference
        ;;
    *) exit 2 ;;
esac
