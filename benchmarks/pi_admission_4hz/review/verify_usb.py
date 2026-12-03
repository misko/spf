"""Recount application-scoped USB bytes from the separate ioctl observer audits."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re


JOB = Path(__file__).resolve().parents[1]
NUMERIC_FIELDS = (
    "monotonic_ns", "pid", "tid", "fd", "urb_type", "endpoint", "requested_length", "actual_length",
    "urb_status", "result", "errno",
)
TRANSFER_EVENTS = {"submit", "reap", "reap_ndelay", "discard", "control", "bulk"}
TRANSFER_NAMES = {1: "interrupt", 2: "control", 3: "bulk"}
LOGICAL_IQ_BYTES_PER_RADIO = 2 * 524_288 * 4
STRACE_USBFS = re.compile(r"</dev/bus/usb/\d+/\d+<[^>]+>>, USBDEVFS_(\w+), .*\) = 0$")


def require(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def read_json(path):
    return json.loads(path.read_text())


def read_transfers(path):
    with path.open(newline="") as stream:
        raw = csv.DictReader(stream, delimiter="\t")
        require(set(raw.fieldnames or ()) == {*NUMERIC_FIELDS, "event", "usbfs_path", "urb_pointer"},
                f"{path.name} observer schema")
        records = [dict(row, **{field: int(row[field], 0) for field in NUMERIC_FIELDS}) for row in raw]
    return sorted(records, key=lambda row: row["monotonic_ns"])


def verify_audit(path, devices, expected_window, capture_events):
    events = read_transfers(path)
    require(len(events) > 2 and events[0]["event"] == "start" and events[-1]["event"] == "end",
            f"{path.name} observer did not bracket process")
    started, finished = (events[i]["monotonic_ns"] for i in (0, -1))
    require(events[-1]["result"] == 0 and len({row["pid"] for row in events}) == 1,
            f"{path.name} observer dropped records or traced extra processes")
    start, drain, admitted = (expected_window[key] for key in ("start_ns", "drained_ns", "admitted"))
    require(started <= start < drain <= finished and admitted > 0, f"{path.name} incomplete audit interval")
    seen_completions = {serial: [] for serial in devices.values()}
    calls = {serial: Counter() for serial in devices.values()}
    errors = {serial: Counter() for serial in devices.values()}
    submitted = {}
    excluded = Counter()
    for row in events[1:-1]:
        event, path_name = row["event"], row["usbfs_path"]
        require(event in TRANSFER_EVENTS, f"{path.name} unknown observer event {event}")
        if path_name not in devices:
            require(path_name.startswith("/dev/bus/usb/"), f"{path.name} unresolved USB descriptor path")
            excluded[path_name] += 1
            continue
        serial = devices[path_name]
        calls[serial][event] += 1
        if row["result"] < 0:
            errors[serial][f"{event}:errno={row['errno']}"] += 1
            continue
        key = (row["pid"], row["fd"], path_name, row["urb_pointer"])
        if event == "submit":
            require(key not in submitted and row["urb_pointer"] not in ("0", "(nil)"),
                    f"{path.name} repeated or unresolved pending URB {key}")
            submitted[key] = row
            continue
        if event == "discard":
            continue
        transfer = TRANSFER_NAMES.get(row["urb_type"])
        require(transfer is not None and 0 <= row["endpoint"] <= 0xff and row["actual_length"] >= 0,
                f"{path.name} undecodable transfer class, direction, or length for {key}")
        if event.startswith("reap"):
            require(key in submitted, f"{path.name} reaped URB has no observed submit {key}")
            submitted_row = submitted.pop(key)
            require(submitted_row["endpoint"] == row["endpoint"]
                    and submitted_row["urb_type"] == row["urb_type"]
                    and row["actual_length"] <= submitted_row["requested_length"],
                    f"{path.name} inconsistent reaped URB {key}")
            submitted_ns = submitted_row["monotonic_ns"]
        else:
            require(transfer == event and row["actual_length"] == row["result"] <= row["requested_length"],
                    f"{path.name} inconsistent synchronous transfer {key}")
            submitted_ns = row["monotonic_ns"]
        if row["urb_status"] != 0:
            errors[serial][f"{event}:urb_status={row['urb_status']}"] += 1
        seen_completions[serial].append(dict(
            transfer=transfer, direction="in" if row["endpoint"] & 0x80 else "out",
            bytes=row["actual_length"], status=row["urb_status"],
            submitted_ns=submitted_ns, completed_ns=row["monotonic_ns"],
        ))
    require(not submitted, f"{path.name} USB completions missing for {len(submitted)} submitted URBs")

    radios = {}
    for serial, completed in seen_completions.items():
        require(not any(item["submitted_ns"] < start <= item["completed_ns"] for item in completed),
                f"{path.name} warmup URB overlapped the scored epoch on {serial}")
        require(not any(start <= item["submitted_ns"] <= drain < item["completed_ns"] for item in completed),
                f"{path.name} drain omitted an in-flight URB on {serial}")
        scored = [item for item in completed if start <= item["completed_ns"] <= drain]
        logical = admitted * LOGICAL_IQ_BYTES_PER_RADIO
        score = byte_totals(scored)
        require(score["by_transfer_and_direction"].get("bulk_in", 0) >= logical,
                f"{path.name} observed bulk-in bytes below logical IQ payload on {serial}")
        captures = account_capture_spans(path.name, serial, scored, capture_events, start, drain, admitted)
        radios[serial] = {
            "calls": dict(calls[serial]), "errors": dict(errors[serial]),
            "full_process": byte_totals(completed), "scored_and_drain": score, "logical_iq_bytes": logical,
            "accepted_capture_calls": captures,
            "scored_and_drain_outside_capture_calls_bytes": score["total_bytes"] - sum(
                call["total_bytes"] for call in captures.values()),
        }
    return {
        "observer_start_ns": started, "observer_end_ns": finished,
        "scored_and_drain_start_ns": start, "scored_and_drain_end_ns": drain,
        "admitted_pairs": admitted, "excluded_device_observations": dict(excluded), "radios": radios,
        "scored_and_drain_observed_bytes": sum(radio["scored_and_drain"]["total_bytes"] for radio in radios.values()),
        "full_process_observed_bytes": sum(radio["full_process"]["total_bytes"] for radio in radios.values()),
    }


def account_capture_spans(label, serial, scored, capture_events, start, drain, admitted):
    calls = {event["capture_id"]: event for event in capture_events if event["event"] == "capture_call"
             and event["serial"] == serial}
    require(len(calls) == admitted, f"{label} expected one {serial} call per admitted pair")
    captures = {}
    previous = start
    for event in capture_events:
        capture = event["capture_id"]
        if event["event"] != "capture_return" or capture not in calls:
            continue
        call = calls[capture]
        if event["receiver"] != call["receiver"]:
            continue
        earliest, refill, latest = (event[key] for key in ("receiver_start_ns", "refill_ns", "at_ns"))
        require(previous <= call["at_ns"] <= earliest < refill <= latest <= drain and capture not in captures,
                f"{label} invalid {serial} capture interval {capture}")
        byteset = byte_totals([item for item in scored if earliest <= item["submitted_ns"]
                              and item["completed_ns"] <= latest])
        require(byteset["by_transfer_and_direction"].get("bulk_in", 0) >= LOGICAL_IQ_BYTES_PER_RADIO,
                f"{label} insufficient in-call bulk IQ for {serial} {capture}")
        captures[capture] = byteset
        previous = latest
    require(len(captures) == admitted, f"{label} missing return for {serial} call")
    return captures


def byte_totals(completed):
    classes = Counter()
    for item in completed:
        classes[f"{item['transfer']}_{item['direction']}"] += item["bytes"]
    return {
        "completed_transfers": len(completed), "by_transfer_and_direction": dict(classes),
        "total_bytes": sum(classes.values()),
        "bytes_from_nonzero_status": sum(item["bytes"] for item in completed if item["status"] != 0),
    }


def verify_qualification(raw, devices):
    qualified = {}
    for path, serial in devices.items():
        bus = path.split("/")[-2]
        prefix = f"observer_qualification_{bus}"
        observed = read_transfers(raw / f"{prefix}.usb.tsv")
        require(observed[0]["event"] == "start" and observed[-1]["event"] == "end"
                and observed[-1]["result"] == 0, f"{prefix} observer failed")
        counts = Counter(row["event"] for row in observed[1:-1] if row["usbfs_path"] == path and row["result"] == 0)
        with (raw / f"{prefix}.strace").open() as stream:
            syscalls = Counter(match.group(1) for line in stream if path in line
                               for match in [STRACE_USBFS.search(line.rstrip())] if match)
        require(counts["submit"] == syscalls["SUBMITURB"]
                and counts["reap"] + counts["reap_ndelay"] == syscalls["REAPURB"] + syscalls["REAPURBNDELAY"]
                and counts["submit"] == counts["reap"] + counts["reap_ndelay"] > 0,
                f"{prefix} observer and strace disagree")
        qualified[serial] = dict(successful_submits=counts["submit"], successful_reaps=counts["submit"])
    return qualified


def verify_job(job, full_evidence=False):
    raw = job / "raw"
    before = read_json(raw / "usb_devices_before.json")
    after = read_json(raw / "usb_devices_after.json")
    require(len(before) == 2 and before == after, "USB device identity changed during audits")
    devices = {description["usbfs"]: serial for serial, description in before.items()}
    require(len(devices) == 2, "USB observation must map two unique device paths")
    results = {}
    for mode in ("on", "off"):
        name = f"byte_audit_{mode}"
        run = job / "results" / name
        summary = read_json(run / "summary.json")
        window = summary["measured_window"]
        with (run / "admission_events.jsonl").open() as stream:
            measured = [event for line in stream if (event := json.loads(line))["epoch"] == "measured"]
        runner_devices = {row["identity"]["serial"]: row["identity"]["uri"]
                          for row in read_json(run / "radio_before.json")}
        require(runner_devices == {serial: desc["uri"] for serial, desc in before.items()},
                f"{name} USB observation and active radio identities disagree")
        results[mode] = verify_audit(raw / f"{name}.usb.tsv", devices, window, measured)
    result = {"devices": before, "audits": results}
    if full_evidence:
        result["qualification"] = verify_qualification(raw, devices)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", type=Path, default=JOB)
    parser.add_argument("--full-evidence", action="store_true",
                        help="cross-check the observer qualification against the original private strace files")
    args = parser.parse_args()
    print(json.dumps(verify_job(args.job, args.full_evidence), indent=2, sort_keys=True))
