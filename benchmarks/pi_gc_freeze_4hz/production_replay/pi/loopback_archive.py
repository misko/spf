"""Write the live fixture observations as a small replayable V7 archive."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import zarr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--live-frames", type=Path, required=True)
    parser.add_argument("--transport", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.live_frames.read_text().splitlines()]
    fixture = json.loads(args.transport.read_text())["expected_iq_sha256"]
    args.out.mkdir()
    with (
        closing(zarr.LMDBStore(str(args.archive), readonly=True, lock=False)) as source_store,
        closing(zarr.LMDBStore(str(args.out))) as target_store,
    ):
        source = zarr.open_group(source_store, mode="r")["receivers"]
        target = zarr.group(store=target_store).create_group("receivers")
        for radio, digests in enumerate(fixture):
            old = source[f"r{radio}"]
            new = target.create_group(f"r{radio}")
            metadata = [row["source"][radio] for row in rows]
            indices = [digests.index(row["sha256"]) for row in metadata]
            for key in ("system_timestamp", "rx_theta_in_pis", "rx_spacing", "rx_lo", "rx_bandwidth"):
                new.array(key, np.array([row[key] for row in metadata], dtype=np.float64))
            new.array("heading", np.array([row["heading_deg"] for row in metadata], dtype=np.float64))
            for key in ("gps_lat", "gps_long", "gps_timestamp"):
                new.array(key, np.zeros(len(rows), dtype=np.float64))
            for key in ("rssis", "gains"):
                new.array(key, old[key][:len(digests)][indices].astype(np.float64))
            iq = old["signal_matrix"]
            matched_iq = new.zeros("signal_matrix", shape=(len(rows), *iq.shape[1:]),
                                   dtype=iq.dtype, chunks=iq.chunks, compressor=iq.compressor)
            for index, source_index in enumerate(indices):
                matrix = iq[source_index]
                if sha256(matrix.tobytes()).hexdigest() != metadata[index]["sha256"]:
                    raise ValueError(f"r{radio} source IQ mismatch at live row {index}")
                matched_iq[index] = matrix


if __name__ == "__main__":
    main()
