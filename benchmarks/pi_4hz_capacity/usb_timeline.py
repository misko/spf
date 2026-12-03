"""Reconstruct host-side USB and receiver timings from the saved byte audits."""

from __future__ import annotations

import csv
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median


JOB = Path(__file__).resolve().parents[1] / "pi_admission_4hz"
BULK = 3
CONTROL = 2


@dataclass(frozen=True)
class Transfer:
    usbfs_path: str
    urb_type: int
    endpoint: int
    requested_bytes: int
    actual_bytes: int
    submit_ns: int
    reap_ns: int

    @property
    def bulk_in(self):
        return self.urb_type == BULK and bool(self.endpoint & 0x80)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def measured_rows(path):
    with path.open() as stream:
        return [row for line in stream if (row := json.loads(line))["epoch"] == "measured"]


def read_transfers(path, start_ns, drain_ns):
    with path.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream, delimiter="\t"), key=lambda row: int(row["monotonic_ns"]))
    first, last = rows[0], rows[-1]
    require(
        first["event"] == "start" and last["event"] == "end" and last["result"] == "0"
        and len({row["pid"] for row in rows}) == 1
        and int(first["monotonic_ns"]) <= start_ns < drain_ns <= int(last["monotonic_ns"]),
        f"{path.name} does not bracket the measured audit",
    )
    pending, measured = {}, []
    for row in rows[1:-1]:
        event = row["event"]
        usbfs_path = row["usbfs_path"]
        key = (row["pid"], row["fd"], usbfs_path, row["urb_pointer"])
        require(row["result"] == "0" and row["urb_status"] == "0", f"Failed USB operation {key}")
        if event == "submit":
            require(key not in pending, f"Duplicate outstanding URB {key}")
            pending[key] = row
            continue
        require(event in {"reap", "reap_ndelay"} and key in pending, f"Unmatched USB event {key}")
        submit = pending.pop(key)
        for field in ("urb_type", "endpoint", "requested_length"):
            require(submit[field] == row[field], f"URB {key} changed {field}")
        requested, actual = int(row["requested_length"]), int(row["actual_length"])
        begin, end = int(submit["monotonic_ns"]), int(row["monotonic_ns"])
        require(0 <= actual <= requested and begin <= end, f"Inconsistent URB {key}")
        if start_ns <= end and begin <= drain_ns:
            require(start_ns <= begin <= end <= drain_ns, f"URB {key} crosses the measured window")
            measured.append(Transfer(usbfs_path, int(row["urb_type"]), int(row["endpoint"]),
                                     requested, actual, begin, end))
    require(not pending, f"{path.name} has unreaped transfers")
    return measured


def infer_payload(transfers, expected_bytes):
    # Search by actual byte count to include a short or split IQ transfer if present.
    candidates = []
    for first, initial in enumerate(transfers):
        if not initial.bulk_in:
            continue
        actual_bytes = 0
        for final in range(first, len(transfers)):
            transfer = transfers[final]
            if not transfer.bulk_in or transfer.endpoint != initial.endpoint:
                break
            actual_bytes += transfer.actual_bytes
            if actual_bytes == expected_bytes:
                candidates.append((first, final + 1))
            if actual_bytes > expected_bytes:
                break
    require(len(candidates) == 1, f"Expected one {expected_bytes}-byte IQ span, found {candidates}")
    return candidates[0]


def transfer_group(transfers):
    bytes_by_endpoint = Counter()
    for transfer in transfers:
        bytes_by_endpoint[f"{transfer.endpoint:#04x}"] += transfer.actual_bytes
    return {
        "first_submit_ns": transfers[0].submit_ns,
        "last_reap_ns": transfers[-1].reap_ns,
        "actual_bytes_by_endpoint": dict(bytes_by_endpoint),
        "transfers": [
            [item.submit_ns, item.reap_ns, f"{item.endpoint:#04x}", item.requested_bytes, item.actual_bytes]
            for item in transfers
        ],
    }


def analyze_receiver(radio, call, returned, transfers):
    start, refill, metadata, destroyed, prepared, snapshot = (
        radio[name] for name in ("start_ns", "refill_ns", "metadata_done_ns",
                                 "buffer_destroyed_ns", "prepared_ns", "snapshot_ns")
    )
    capture_return = returned["at_ns"]
    require(
        call["at_ns"] <= start < refill < metadata < destroyed < prepared < snapshot <= capture_return
        and (start, refill) == (returned["receiver_start_ns"], returned["refill_ns"])
        and radio["transport_iq_bytes"] == returned["transport_iq_bytes"],
        f"Inconsistent receiver timestamps for {call['capture_id']} receiver {call['receiver']}",
    )
    receive = [item for item in transfers if start <= item.submit_ns <= item.reap_ns <= refill]
    attributes = [item for item in transfers if refill <= item.submit_ns <= item.reap_ns <= metadata]
    destroy = [item for item in transfers if metadata <= item.submit_ns <= item.reap_ns <= destroyed]
    require(
        len(receive) + len(attributes) + len(destroy) == len(transfers)
        and attributes and destroy and destroy[-1].urb_type == CONTROL
        and all(first.reap_ns <= second.submit_ns for first, second in zip(transfers, transfers[1:])),
        "Unexpected USB sequence within a receiver call",
    )
    expected_bytes = radio["transport_iq_bytes"]
    first, end = infer_payload(receive, expected_bytes)
    payload = receive[first:end]
    require(first > 0 and end == len(receive), "IQ payload must finish the observed rx() USB sequence")
    request = max(
        (index for index in range(first) if receive[index].urb_type == BULK and not receive[index].bulk_in),
        default=0,
    )
    require(request > 0, "Expected open/setup and a bulk OUT request before IQ")
    setup, read = receive[:request], receive[request:first]
    return {
        "receiver": call["receiver"],
        "serial": call["serial"],
        "usbfs_path": payload[0].usbfs_path,
        "logical_iq_bytes": expected_bytes,
        "capture_call_ns": call["at_ns"],
        "receiver_start_ns": start,
        "pyadi_rx_return_ns": refill,
        "metadata_done_ns": metadata,
        "buffer_destroyed_ns": destroyed,
        "prepared_ns": prepared,
        "snapshot_ns": snapshot,
        "capture_return_ns": capture_return,
        "usb_groups": {
            "pre_read_setup": transfer_group(setup),
            "likely_read_request_and_reply_prefix": transfer_group(read),
            "inferred_iq_payload": transfer_group(payload),
            "rssi_gain_reads": transfer_group(attributes),
            "buffer_destroy": transfer_group(destroy),
        },
        "durations_ns": {
            "receiver_start_to_first_usb_submit": receive[0].submit_ns - start,
            "pre_read_setup_usb_span": setup[-1].reap_ns - setup[0].submit_ns,
            "longest_pre_read_setup_urb": max(item.reap_ns - item.submit_ns for item in setup),
            "likely_read_request_submit_to_first_payload_submit": payload[0].submit_ns - read[0].submit_ns,
            "payload_submit_to_reap_span": payload[-1].reap_ns - payload[0].submit_ns,
            "payload_urbs_outstanding_sum": sum(item.reap_ns - item.submit_ns for item in payload),
            "last_payload_reap_to_pyadi_rx_return": refill - payload[-1].reap_ns,
            "pyadi_rx": refill - start,
            "rssi_gain_reads": metadata - refill,
            "buffer_destroy": destroyed - metadata,
            "buffer_destroy_final_control_urb": destroy[-1].reap_ns - destroy[-1].submit_ns,
            "iq_prepare_and_validate": prepared - destroyed,
            "snapshot_and_average_phase": snapshot - prepared,
            "snapshot_to_capture_return": capture_return - snapshot,
            "receiver_start_to_capture_return": capture_return - start,
        },
    }


def analyze_pair(frame, receivers):
    groups = [row["usb_groups"]["inferred_iq_payload"] for row in receivers]
    starts = [group["first_submit_ns"] for group in groups]
    ends = [group["last_reap_ns"] for group in groups]
    dispatch, ready = frame["dispatch_ns"], frame["capture_ready_ns"]
    require(
        all(dispatch <= row["capture_call_ns"] <= row["capture_return_ns"] <= ready for row in receivers),
        f"{frame['capture_id']} receiver calls lie outside pair bounds",
    )
    last_rx = max(row["pyadi_rx_return_ns"] for row in receivers)
    return {
        "capture_id": frame["capture_id"],
        "dispatch_ns": dispatch,
        "capture_ready_ns": ready,
        "receivers": receivers,
        "durations_ns": {
            "dispatch_to_first_payload_submit": min(starts) - dispatch,
            "both_payload_submit_to_reap_span": max(ends) - min(starts),
            "payload_span_overlap": max(0, min(ends) - max(starts)),
            "last_payload_reap_to_latest_pyadi_rx_return": last_rx - max(ends),
            "dispatch_to_latest_pyadi_rx_return": last_rx - dispatch,
            "latest_pyadi_rx_return_to_pair_ready": ready - last_rx,
            "last_payload_reap_to_pair_ready": ready - max(ends),
            "dispatch_to_last_payload_reap": max(ends) - dispatch,
            "dispatch_to_pair_ready": ready - dispatch,
        },
    }


def duration_summary(rows):
    summary = {}
    for key in rows[0]["durations_ns"]:
        samples = [row["durations_ns"][key] for row in rows]
        summary[key] = {
            "min": min(samples) / 1e6,
            "median": median(samples) / 1e6,
            "max": max(samples) / 1e6,
        }
    return summary


def analyze_audit(mode, devices):
    name = f"byte_audit_{mode}"
    run = JOB / "results" / name
    window = read_json(run / "summary.json")["measured_window"]
    transfers = read_transfers(JOB / "raw" / f"{name}.usb.tsv", window["start_ns"], window["drained_ns"])
    events = measured_rows(run / "admission_events.jsonl")
    frames = measured_rows(run / "frames.jsonl")
    calls, returns = (
        {(row["capture_id"], row["receiver"]): row for row in events if row["event"] == kind}
        for kind in ("capture_call", "capture_return")
    )
    admitted = {row["capture_id"] for row in events
                if row["event"] == "opportunity" and row["outcome"] == "admitted"}
    expected = {(capture, receiver) for capture in admitted for receiver in range(len(devices))}
    runner_devices = {row["identity"]["serial"]: row["identity"]["uri"]
                      for row in read_json(run / "radio_before.json")}
    require(
        len(admitted) == window["admitted"] == len(frames)
        and {frame["capture_id"] for frame in frames} == admitted
        and calls.keys() == returns.keys() == expected
        and runner_devices == {serial: device["uri"] for serial, device in devices.items()},
        f"{name} capture and admission records disagree",
    )
    pairs, matched = [], Counter()
    for frame in frames:
        receivers = []
        for receiver, radio in enumerate(frame["radios"]):
            key = (frame["capture_id"], receiver)
            call, returned = calls[key], returns[key]
            path = devices[call["serial"]]["usbfs"]
            in_call = [
                item for item in transfers if item.usbfs_path == path
                and radio["start_ns"] <= item.submit_ns <= item.reap_ns <= returned["at_ns"]
            ]
            matched.update(in_call)
            receivers.append(analyze_receiver(radio, call, returned, in_call))
        require({row["serial"] for row in receivers} == devices.keys(), "Pair must use both radios")
        pairs.append(analyze_pair(frame, receivers))
    require(matched == Counter(transfers), f"{name} has unassigned or multiply assigned transfers")
    return {
        "admitted_pairs": len(pairs),
        "measured_transfers": len(transfers),
        "measured_actual_bytes": sum(item.actual_bytes for item in transfers),
        "pair_summary_ms": duration_summary(pairs),
        "receiver_summary_ms": {
            serial: duration_summary([row for pair in pairs for row in pair["receivers"] if row["serial"] == serial])
            for serial in devices
        },
        "pairs": pairs,
    }


def main():
    devices = read_json(JOB / "raw" / "usb_devices_before.json")
    require(len(devices) == 2 and devices == read_json(JOB / "raw" / "usb_devices_after.json"),
            "Expected unchanged identities for both observed USB radios")
    output = {
        "method": {
            "sources": [
                "../pi_admission_4hz/raw/byte_audit_{off,on}.usb.tsv",
                "../pi_admission_4hz/raw/usb_devices_{before,after}.json",
                "../pi_admission_4hz/raw/iio_{001_008,003_004}.txt",
                "../pi_admission_4hz/results/byte_audit_{off,on}/"
                "{admission_events.jsonl,frames.jsonl,summary.json,radio_before.json,live_admission.json}",
            ],
            "scope": "Measured epoch and drain from each separate instrumented byte audit. "
            "Warmup, setup, and teardown outside measured receiver calls are excluded.",
            "clocks": "CLOCK_MONOTONIC. Submit is timestamped before the ioctl; reap after the "
            "userspace reap ioctl returns. The span includes host/device waiting and can include reap delay. "
            "Neither bus packet timing nor RF sample time is available.",
            "payload": "Unique contiguous same-endpoint bulk-IN sequence within rx() summing to the "
            "logical CS16 byte count by actual reaped lengths. The last pre-IQ bulk OUT and its small "
            "bulk IN replies form the likely read request and reply prefix.",
            "protocol_inference": "Both devices enumerate iio:device5 as cf-ad9361-lpc with four scan "
            "channels. The captured sizes and order agree with libiio v0.24 pipe open (zero data), "
            "OPEN (34 bytes), TIMEOUT (14), READBUF (29), byte count (8), channel mask (9), "
            "four 1 MiB reads, and later CLOSE (19) and pipe close (zero data). The trace records "
            "lengths and direction without command or reply contents.",
            "protocol_sources": [
                "https://github.com/analogdevicesinc/libiio/blob/v0.24/usb.c#L159-L194",
                "https://github.com/analogdevicesinc/libiio/blob/v0.24/usb.c#L230-L304",
                "https://github.com/analogdevicesinc/libiio/blob/v0.24/usb.c#L534-L551",
                "https://github.com/analogdevicesinc/libiio/blob/v0.24/iiod-client.c#L314-L326",
                "https://github.com/analogdevicesinc/libiio/blob/v0.24/iiod-client.c#L588-L712",
            ],
            "boundaries": "Receiver start, PyADI rx() return, RSSI/gain done, buffer destruction, IQ "
            "preparation, snapshot, and callback are runner timestamps. The gap from final payload reap "
            "to rx() return has no observed USB transfer on that radio or fine-grained host CPU attribution. "
            "The CPU-side stages after destruction are elapsed times and can include scheduling.",
            "transfer_columns": ["submit_ns", "reap_ns", "endpoint", "requested_bytes", "actual_bytes"],
            "overlap": "Intersection of host-observed payload spans, including submit-to-reap waiting.",
        },
        "devices": {serial: {"uri": device["uri"], "usbfs_path": device["usbfs"]}
                    for serial, device in devices.items()},
        "audits": {mode: analyze_audit(mode, devices) for mode in ("off", "on")},
    }
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
