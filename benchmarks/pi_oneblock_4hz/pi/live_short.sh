#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19

bash pi/case.sh live_capture_01 capture 32 8 plain
bash pi/case.sh live_pf_01 pf 64 8 plain
bash pi/case.sh live_audit_01 pf 42 8 traced --stalls 8,25 --stall-ticks 8 --audit-queues
