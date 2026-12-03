"""Check the initial and restored radio states from independent ordinary reads."""

import json
from pathlib import Path
import sys


def static_settings(path, event):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    receivers = [row["receivers"] for row in records if row["event"] == event]
    if len(receivers) != 1 or len(receivers[0]) != 2:
        raise RuntimeError(f"Missing {event} readback in {path}")
    stable = {}
    for entry in receivers[0]:
        identity, state = entry["identity"], entry["state"].copy()
        for channel in range(2):
            if state[f"mode{channel}"] != "manual":
                state.pop(f"gain{channel}")
        stable[identity["serial"]] = {
            "identity": identity,
            "settings": state,
            "host_scan_mask": entry.get("final_local_scan_mask", identity["initial_local_scan_mask"]),
        }
    return stable


if __name__ == "__main__":
    before, after = map(Path, sys.argv[1:])
    baseline = static_settings(before, "settings_before")
    actual = static_settings(after, "settings_after")
    if baseline != actual:
        raise RuntimeError(f"Preflight and postflight stable radio settings differ: {baseline!r} != {actual!r}")
    print(json.dumps({"matches_preflight": True, "radios": actual}, indent=2))
