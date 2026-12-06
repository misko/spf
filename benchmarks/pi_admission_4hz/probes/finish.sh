#!/usr/bin/env bash
set -euo pipefail
job="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd -- "$job"
test "$(ps -p "$$" -o ni= | xargs)" = 19
python=/home/pi/spf-virtualenv/bin/python
set -o noclobber

bash probes/run_case.sh postflight describe off
"$python" -B probes/discover_radios.py after
bash probes/host_snapshot.sh > raw/pi_host_after.txt
"$python" -B probes/preservation.py after > results/preservation_after.json
sha256sum --quiet -c raw/runner.sha256
(cd ../2026_12_01_live_dual_usb && sha256sum --quiet -c raw/runner.sha256 && sha256sum --quiet -c raw/remote_evidence.sha256)
(cd ../2026_11_29_no_record && sha256sum --quiet -c results/frozen_runner.sha256)
"$python" -B - <<'PY' > results/radio_preservation.json
import json
from pathlib import Path


def get_static(radio):
    stable = radio['state'].copy()
    for channel in range(2):
        if stable[f'mode{channel}'] != 'manual':
            stable.pop(f'gain{channel}')
    return stable


before, after = (json.loads(Path(f'results/{phase}/radio_before.json').read_text())
                 for phase in ('preflight', 'postflight'))
identities_match = [row['identity'] for row in before] == [row['identity'] for row in after]
rf_match = list(map(get_static, before)) == list(map(get_static, after))
print(json.dumps(dict(identities_match=identities_match, observed_rf_state_matches=rf_match,
                      phase_register_read=False, kernel_buffer_count_read=False), indent=2))
if not identities_match or not rf_match:
    raise SystemExit(1)
PY
find results -path '*/iq.zarr/data.mdb' -exec stat --format='%n %s %b' {} + \
    > raw/archive_inventory.txt
find raw results -type f ! -path '*/iq.zarr/*' ! -name remote_evidence.sha256 -print0 \
    | sort -z | xargs -0 -r sha256sum > raw/remote_evidence.sha256
