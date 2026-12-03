"""Check Pi production replay against the frozen original Pi runner evidence."""

import argparse
import gzip
from hashlib import file_digest, sha256
import json
from math import isfinite
from pathlib import Path
from statistics import quantiles
from struct import pack


REFERENCE = Path(__file__).resolve().parents[2] / "replay/evidence.json.gz"
ORIGINAL_TRACE_SHA256 = "c75ad422821ade5c3651007eb73055078be88e6ac98a819bd9587cc3361e87e5"
DTYPE = {"float32": "<f4", "float64": "<f8", "int64": "<i8"}
HEADS = ("single", "paired")
ESTIMATES = ("mean", "variance")
REPLAY_FIELDS = ("source_rows", "source_timestamps", "source_iq", "model_inputs", "model_heads",
                 "pf_mean", "pf_variance", "pf_particles_and_weights")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(path):
    open_trace = gzip.open if path.suffix == ".gz" else open
    with open_trace(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def array_digest(archived):
    _, dtype, shape, digest = archived
    return [DTYPE[dtype], shape, digest]


def mapping_digest(mapping):
    return sha256(json.dumps(mapping, sort_keys=True).encode()).hexdigest()


def north_likelihoods(row):
    return [mapping_digest({key: ["<f4", [1, 65], sha256(pack("<65f", *row[f"{key}_likelihoods"][radio])).hexdigest()]
                            for key in HEADS}) for radio in range(2)]


def emitted_estimate(row):
    return [["<f8", [2], sha256(pack("<2d", *row[key])).hexdigest()] for key in ESTIMATES]


def verify_replay(production, archived, exact_north=None):
    require(len(production) == len(archived) == 80, "Expected all 80 pairs from the two runs")
    for index, (result, original) in enumerate(zip(production, archived, strict=True)):
        require(result["frame"] == original["frame"] == index, f"Out of order frame {index}")
        require(result["warmup"] is original["warmup"] is (index < 8), f"Wrong warmup flag at frame {index}")
        require(result["heading_source"] == "archive", f"Pose does not come from archive at frame {index}")
        radios = result["source"]
        require(len(radios) == 2, f"Missing receiver at frame {index}")
        for ridx, (actual, saved) in enumerate(zip(radios, original["radio"], strict=True)):
            require(actual["index"] == saved["source_index"] and actual["sha256"] == saved["iq_sha256"]
                    and actual["system_timestamp"] == saved["source_timestamp_s"],
                    f"Source identity mismatch at frame {index}, r{ridx}")
        inputs = {key: array_digest(value) for key, value in original["inputs"].items()}
        heads = {key: array_digest(value) for key, value in original["heads"].items()}
        require(result["model_inputs"] == mapping_digest(inputs), f"Model inputs differ at frame {index}")
        require(result["heads"] == heads, f"Model heads differ at frame {index}")
        require(emitted_estimate(result) == result["estimate"] == [array_digest(original["pf"][key]) for key in ESTIMATES],
                f"PF mean or variance differs at frame {index}")
        require(result["particles_and_weights"] == [array_digest(original["pf"][key]) for key in ("particles", "weights")],
                f"PF particles or weights differ at frame {index}")
        if exact_north is not None:
            require(result["north_likelihoods"] == north_likelihoods(exact_north[index]),
                    f"North-rotated likelihoods differ at frame {index}")
    return {"pairs": len(production), "warmup_pairs": 8, "scored_pairs": 72,
            "identical": [*REPLAY_FIELDS, *(["north_likelihoods"] if exact_north is not None else [])]}


def verify_loopback(rows, transport):
    expected_digests = transport["expected_iq_sha256"]
    require(len(rows) > 8, "Live run never reached scored inference")
    require(len(transport["radios"]) == len(expected_digests) == 2, "Missing loopback receiver")
    for index, radio in enumerate(transport["radios"]):
        commands = radio["commands"]
        require(radio["completed_refills"] == commands["READBUF"] == len(rows) + 1 and not radio["unexpected"],
                f"Unexpected fixture behavior or unconsumed IQ at r{index}")
        require(commands["OPEN"] == commands["CLOSE"] and commands["OPEN"] >= 1,
                f"Live run did not close all native buffers at r{index}")
        set_commands = [command for command in radio["control_commands"] if command[0] == "SET"]
        require(set_commands == [["SET", "iio:device0", "BUFFERS_COUNT", count] for count in ("1", "4")],
                f"Live run did not reserve one kernel block and restore four at r{index}")
    for index, row in enumerate(rows):
        expected = [receiver[index + 1] for receiver in expected_digests]
        require(row["frame"] == index and row["warmup"] is (index < 8), f"Wrong live frame sequence at {index}")
        require([radio["sha256"] for radio in row["source"]] == expected, f"Wire IQ changed at live frame {index}")
        require(set(row["heads"]) == set(HEADS) and all(
            value[:2] == ["<f4", [2, 1, 65]] for value in row["heads"].values()),
            f"Missing or invalid model heads at live frame {index}")
        require(emitted_estimate(row) == row["estimate"] and all(
            isfinite(value) for key in ESTIMATES for value in row[key]), f"Invalid live PF estimate at {index}")
    return {"pairs": len(rows), "warmup_pairs": 8, "scored_pairs": len(rows) - 8,
            "transport": transport["transport"], "native_refills": [x["completed_refills"] for x in transport["radios"]],
            "discarded_priming_pairs": 1, "wire_iq_bytes": (len(rows) + 1) * 2 * transport["samples_per_channel"] * 8,
            "exact_decoded_iq": True, "model_heads_and_finite_pf_estimates": True}


def verify_matched_loopback(live, replay):
    require(len(live) == len(replay) == 16, "Matched loopback replay expected all 16 emitted pairs")
    outputs = ("model_inputs", "heads", "north_likelihoods", "estimate", "particles_and_weights")
    source_fields = ("system_timestamp", "heading_deg", "rx_theta_in_pis", "rx_spacing", "rx_lo", "rx_bandwidth", "sha256")
    for index, (live_row, replay_row) in enumerate(zip(live, replay, strict=True)):
        require(live_row["frame"] == replay_row["frame"] == index, f"Out of order matched loopback frame {index}")
        for actual, expected in zip(live_row["source"], replay_row["source"], strict=True):
            require(all(actual[key] == expected[key] for key in source_fields), f"Matched source differs at frame {index}")
        require(all(live_row[key] == replay_row[key] for key in outputs), f"Matched inference differs at frame {index}")
        require(emitted_estimate(live_row) == emitted_estimate(replay_row) == replay_row["estimate"],
                f"Matched emitted PF mean or variance differs at frame {index}")
    return {"pairs": len(live), "identical_source_fields": list(source_fields), "identical_outputs": list(outputs)}


def verify_hardware(rows, run):
    require(len(rows) == 80, "Physical live run must have 80 warmup + scored estimates")
    diagnostics = run["diagnostics"]
    warmup, scored = rows[:8], rows[8:]
    for index, row in enumerate(rows):
        require(row["frame"] == index and row["warmup"] is (index < 8), f"Wrong hardware order at {index}")
        require(row["heading_source"] == "fixed" and len(row["source"]) == 2
                and all(r["heading_deg"] == 0.0 and r["index"] == row["pair_index"] for r in row["source"]),
                f"Invalid physical source identity at frame {index}")
        require(row["scheduled_monotonic_ns"] <= row["ready_monotonic_ns"] <= row["estimated_at_monotonic_ns"],
                f"Out of order hardware timestamps at frame {index}")
        require(all(isfinite(value) for key in ESTIMATES for value in row[key]), f"Nonfinite hardware estimate at {index}")
    warmup_counts, scored_counts = (next(event["counts"] for event in diagnostics
                                        if event["event"] == "admission" and event["phase"] == phase)
                                    for phase in ("warmup", "measured"))
    skipped = ("acquisition_busy", "downstream_full", "expired_offer")
    warmup_offered = warmup_counts["admitted"] + sum(warmup_counts.get(key, 0) for key in skipped)
    scored_offered = scored_counts["admitted"] + sum(scored_counts.get(key, 0) for key in skipped)
    require(warmup_counts["completed"] == 8 == warmup_counts["admitted"]
            and warmup_offered == warmup[-1]["pair_index"] + 1, "Warmup admission counters do not match the trace")
    require(scored_counts["completed"] == scored_counts["admitted"] == scored_offered == 72
            and scored_counts.get("expired_ready", 0) == 0, "Physical run missed a scored estimate")
    require([row["pair_index"] for row in scored] == list(range(warmup_offered, warmup_offered + 72)),
            "Hardware scored ticks are out of order")
    require(all(b["scheduled_monotonic_ns"] - a["scheduled_monotonic_ns"] == 250_000_000
                for a, b in zip(scored, scored[1:])), "Physical live scheduler did not run at 4 Hz")
    freeze, = [event for event in diagnostics if event["event"] == "gc_freeze"]
    trim, = [event for event in diagnostics if event["event"] == "malloc_trim"]
    require(warmup[-1]["estimated_at_monotonic_ns"] <= freeze["started_ns"] < freeze["finished_ns"]
            <= scored[0]["scheduled_monotonic_ns"] and freeze["frozen"] > 0, "GC freeze is outside the phase boundary")
    require(trim["completed"] == 64 and trim["result"] in (0, 1)
            and scored[63]["estimated_at_monotonic_ns"] <= trim["started_ns"] < trim["finished_ns"]
            <= scored[64]["estimated_at_monotonic_ns"], "Could not verify allocator trim at the scored boundary")
    for index, (old, new) in enumerate(zip(run["radio_before"], run["radio_after"], strict=True)):
        for key in ("serial", "firmware", "scan_mask", "idle_queue_bytes", "ordinary_held_block_pending_bytes",
                    "inferred_ordinary_kernel_blocks"):
            require(old[key] == new[key], f"Physical radio r{index} {key} changed")
        require(old["scan_mask"] == [0] * 4 and old["idle_queue_bytes"] == 0
                and old["inferred_ordinary_kernel_blocks"] == 4
                and old["ordinary_held_block_pending_bytes"] == [12_582_912] * 3,
                f"Physical radio r{index} did not have the original four-block buffer depth")
        before, after = old["state"], new["state"]
        agc = {f"gain{lane}" for lane in range(2) if before[f"mode{lane}"] != "manual"}
        require(all(before[key] == after[key] for key in before.keys() - agc), f"Physical radio r{index} settings changed")
        require(all(float(gain.split()[0]) <= -80 for gain in before["tx"]["gains"])
                and all(value == "0" for value in before["tx"]["dds_raw"]), f"Physical radio r{index} TX was active")

    gaps = [b["estimated_at_monotonic_ns"] - a["estimated_at_monotonic_ns"] for a, b in zip(scored, scored[1:])]
    scheduled_age = [row["estimated_at_monotonic_ns"] - row["scheduled_monotonic_ns"] for row in scored]
    ready_age = [row["estimated_at_monotonic_ns"] - row["ready_monotonic_ns"] for row in scored]
    timing = {key: {"p95": round(quantiles(values, n=100, method="inclusive")[94] / 1e6, 3),
                    "max": round(max(values) / 1e6, 3)} for key, values in (
        ("output_gap", gaps), ("scheduled_to_estimate", scheduled_age), ("ready_to_estimate", ready_age),
    )}
    return {
        "warmup_offered": warmup_offered, "scored_offered": scored_offered,
        "warmup_counts": warmup_counts, "scored_counts": scored_counts,
        "scored_tick_range": [scored[0]["pair_index"], scored[-1]["pair_index"]],
        "timing_ms": timing, "allocator_trim": trim, "scored_pairs_after_trim": len(scored) - trim["completed"],
        "ordinary_kernel_blocks_before_and_after": 4, "static_radio_settings_restored": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--production", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--original-frames", type=Path)
    parser.add_argument("--live", type=Path)
    parser.add_argument("--loopback", type=Path)
    parser.add_argument("--live-replay", type=Path)
    parser.add_argument("--hardware", type=Path)
    parser.add_argument("--hardware-run", type=Path)
    args = parser.parse_args()
    if bool(args.live) != bool(args.loopback):
        parser.error("Use --live and --loopback together")
    if args.live_replay and not args.live:
        parser.error("Use --live-replay with --live and --loopback")
    if bool(args.hardware) != bool(args.hardware_run):
        parser.error("Use --hardware and --hardware-run together")
    with gzip.open(args.reference, "rt") as stream:
        archived = json.load(stream)["runs"]["original"]
    require(archived["host"] == "pispf01" and archived["modes"]["architecture"] == "aarch64",
            "Expected the original Pi archive reference")
    exact_north = None
    if args.original_frames:
        with args.original_frames.open("rb") as stream:
            require(file_digest(stream, "sha256").hexdigest() == ORIGINAL_TRACE_SHA256, "Wrong original frame trace")
        exact_north = records(args.original_frames)
    result = {"replay": verify_replay(records(args.production), archived["frame"], exact_north)}
    if args.live:
        live = records(args.live)
        result["live_loopback"] = verify_loopback(live, json.loads(args.loopback.read_text()))
        if args.live_replay:
            result["matched_loopback_replay"] = verify_matched_loopback(live, records(args.live_replay))
    if args.hardware:
        result["hardware"] = verify_hardware(records(args.hardware), json.loads(args.hardware_run.read_text()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
