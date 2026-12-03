"""Verify ordinary unmodified opens reach a full three-block pending queue."""

from collections import Counter
import json
from pathlib import Path
import sys


def main():
    rows = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
    required_bytes = 3 * 524_288 * 8
    counts = Counter()
    for row in rows:
        if row["event"] == "error":
            raise RuntimeError(row)
        if row["event"] == "data_available":
            if row.get("allocated_bytes") != required_bytes:
                raise RuntimeError(row)
            counts[row["radio"], row["phase"]] += 1
    if counts != {(radio, phase): 6 for radio in (0, 1) for phase in ("before_capture", "after_capture")}:
        raise RuntimeError(counts)
    if any(row.get("mismatches") or row.get("error") for row in next(
        row["receivers"] for row in rows if row["event"] == "settings_after"
    )):
        raise RuntimeError("Radio readback differs after depth check")
    print(json.dumps({
        "allocated_bytes_at_every_read": required_bytes,
        "observations": sum(counts.values()),
        "inferred_ordinary_kernel_blocks_per_radio": 4,
        "interpretation": "3 completed blocks plus the one block held after DMA dequeue",
    }, indent=2))


if __name__ == "__main__":
    main()
