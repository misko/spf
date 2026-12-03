#!/usr/bin/env bash
set -euo pipefail
umask 077
source "$(dirname -- "$0")/env.sh"
test "$(ps -p "$$" -o ni= | xargs)" = 19
test -s results/depth_before.json
exec 8>>"$job/capture.lock"
flock -n 8
set -o noclobber

# Run only after a failed benchmark process has exited and teardown is unverified.
timeout 30s "$python" -B - > "results/restoration_$(date -u +%Y%m%dT%H%M%S).jsonl" <<'PY'
import json
from pathlib import Path

import iio

bindings = json.loads(Path("probes/radio_bindings.json").read_text())
for serial, uri in bindings.items():
    context = iio.Context(uri)
    context.set_timeout(3000)
    if context.attrs.get("hw_serial") != serial:
        raise RuntimeError(f"Unexpected serial on {uri}")
    adc = context.find_device("cf-ad9361-lpc")
    if adc.buffer_attrs["data_available"].value != "0":
        raise RuntimeError(f"Unexpected pending data on {uri}")
    result = adc.set_kernel_buffers_count(4)
    if result not in (0, None):
        raise RuntimeError(f"Restoration returned {result} on {uri}")
    print(json.dumps({"serial": serial, "uri": uri, "restored_kernel_blocks": 4}), flush=True)
    del adc, context
PY
