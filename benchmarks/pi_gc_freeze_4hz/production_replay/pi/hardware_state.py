"""Verify the attached radios match the qualified receive-only bench state."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
from time import sleep

import iio
import yaml


QUALIFIED_DEPTH = 4
SAMPLES = 524_288
BODY_BYTES = SAMPLES * 8


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def require_idle(uri):
    bus, number, _interface = (int(part) for part in uri.removeprefix("usb:").split("."))
    usb = Path(f"/dev/bus/usb/{bus:03d}/{number:03d}")
    require(usb.exists(), f"Missing USB device {usb}")
    result = subprocess.run(["sudo", "-n", shutil.which("fuser"), str(usb)], capture_output=True, text=True, check=False)
    require(result.returncode == 1 and not result.stderr.strip() and not result.stdout.strip(),
            f"Cannot confirm exclusive access to {uri}: {result.stderr.strip()} {result.stdout.strip()}")


def capture_state(ctx):
    phy = ctx.find_device("ad9361-phy")
    adc = ctx.find_device("cf-ad9361-lpc")
    dds = ctx.find_device("cf-ad9361-dds-core-lpc")
    r0, r1 = [phy.find_channel(f"voltage{lane}") for lane in range(2)]
    lo = phy.find_channel("altvoltage0", is_output=True)
    tx = phy.find_channel("altvoltage1", is_output=True)
    return {
        "state": {
            "fir": phy.find_channel("out").attrs["voltage_filter_fir_en"].value,
            "sample_rate": r0.attrs["sampling_frequency"].value,
            "sample_rate1": r1.attrs["sampling_frequency"].value,
            "bandwidth": r0.attrs["rf_bandwidth"].value,
            "bandwidth1": r1.attrs["rf_bandwidth"].value,
            "lo": lo.attrs["frequency"].value,
            "rx_powerdown": lo.attrs["powerdown"].value,
            "phase_inversion_debug_attr": phy.debug_attrs["adi,rx1-rx2-phase-inversion-enable"].value,
            "dual_rx_debug_attr": phy.debug_attrs["adi,2rx-2tx-mode-enable"].value,
            "mode0": r0.attrs["gain_control_mode"].value,
            "mode1": r1.attrs["gain_control_mode"].value,
            "gain0": r0.attrs["hardwaregain"].value,
            "gain1": r1.attrs["hardwaregain"].value,
            "fir_table": phy.attrs["filter_fir_config"].value,
            "rx_path_rates": phy.attrs["rx_path_rates"].value,
            "tx": {
                "lo": tx.attrs["frequency"].value,
                "powerdown": tx.attrs["powerdown"].value,
                "gains": [phy.find_channel(f"voltage{lane}", is_output=True).attrs["hardwaregain"].value
                          for lane in range(2)],
                "dds_raw": [channel.attrs["raw"].value for channel in dds.channels if "raw" in channel.attrs],
            },
        },
        "serial": ctx.attrs["hw_serial"], "firmware": ctx.attrs["fw_version"],
        "scan_mask": [int(channel.enabled) for channel in adc.channels],
        "idle_queue_bytes": int(adc.buffer_attrs["data_available"].value),
    }


def check_qualified(actual, reference, uri):
    identity = reference["identity"]
    for key in ("serial", "firmware", "scan_mask"):
        expected_key = "initial_local_scan_mask" if key == "scan_mask" else key
        require(actual[key] == identity[expected_key], f"{uri} {key} differs from the qualification")
    state = actual["state"]
    reference_state = reference["state"]
    changing_agc = {f"gain{lane}" for lane in range(2) if reference_state[f"mode{lane}"] != "manual"}
    for key, expected in reference_state.items():
        require(key in changing_agc or state[key] == expected, f"{uri} {key} differs from the qualification")
    require(actual["idle_queue_bytes"] == 0, f"{uri} has a pending capture")
    require(all(float(value.split()[0]) <= -80 for value in state["tx"]["gains"]), f"{uri} TX gain is unmuted")
    require(state["tx"]["dds_raw"] and all(value == "0" for value in state["tx"]["dds_raw"]), f"{uri} DDS is enabled")


def measure_depth(ctx):
    adc = ctx.find_device("cf-ad9361-lpc")
    before = [channel.enabled for channel in adc.channels]
    try:
        for channel in adc.channels:
            channel.enabled = True
        buffer = iio.Buffer(adc, SAMPLES, False)
        try:
            require(iio._buffer_refill(buffer._buffer) == BODY_BYTES, "Short ordinary-IIO depth probe refill")
            readings = []
            for _ in range(3):
                sleep(0.25)
                readings.append(int(adc.buffer_attrs["data_available"].value))
            require(readings == [BODY_BYTES * (QUALIFIED_DEPTH - 1)] * 3,
                    f"Expected three pending blocks while holding one: {readings}")
            return readings
        finally:
            del buffer
    finally:
        for channel, enabled in zip(adc.channels, before, strict=True):
            channel.enabled = enabled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualified-config", type=Path, required=True)
    parser.add_argument("--qualified-state", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--radio-config", type=Path)
    parser.add_argument("--depth", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.qualified_config.read_text())
    reference = json.loads(args.qualified_state.read_text())
    uris = [radio["receiver-uri"].removeprefix("pluto://") for radio in config["receivers"]]
    for uri in uris:
        require_idle(uri)
    contexts = [iio.Context(uri) for uri in uris]
    for ctx in contexts:
        ctx.set_timeout(3000)
    states = [capture_state(ctx) for ctx in contexts]
    for state, expected, uri in zip(states, reference, uris, strict=True):
        check_qualified(state, expected, uri)
    if args.depth:
        with ThreadPoolExecutor(max_workers=2) as workers:
            depth_readings = list(workers.map(measure_depth, contexts))
        for state, readings in zip(states, depth_readings, strict=True):
            state["ordinary_held_block_pending_bytes"] = readings
            state["inferred_ordinary_kernel_blocks"] = QUALIFIED_DEPTH
        for ctx, expected, uri in zip(contexts, reference, uris, strict=True):
            check_qualified(capture_state(ctx), expected, uri)
    del contexts
    with args.output.open("x") as stream:
        json.dump(states, stream, indent=2, sort_keys=True)
        stream.write("\n")
    if args.radio_config:
        require(args.depth, "Live config requires the measured ordinary kernel buffer depth")
        for radio in config["receivers"]:
            radio["rx-buffers"] = QUALIFIED_DEPTH
        with args.radio_config.open("x") as stream:
            yaml.safe_dump(config, stream)


if __name__ == "__main__":
    main()
