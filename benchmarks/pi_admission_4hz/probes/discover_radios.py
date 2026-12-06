"""Map the pinned hardware serials to current IIO and usbfs paths."""

import json
from pathlib import Path
import re
import subprocess
import sys


SERIALS = ("1040007c4a94000211000b009186843ef2", "104000bac4950008230026001b440a003a")
USB_DEVICES = Path("/sys/bus/usb/devices")


def save(path, value):
    with path.open("x") as output:
        json.dump(value, output, indent=2)
        output.write("\n")


def main():
    phase = sys.argv[1]
    if phase not in {"before", "after"}:
        raise ValueError(phase)
    discovery = subprocess.run(["iio_info", "-s"], text=True, capture_output=True, check=True, timeout=15)
    with Path(f"raw/discovery_{phase}.txt").open("x") as output:
        output.write(discovery.stdout + discovery.stderr)
    bindings = {}
    devices = {}
    for serial in SERIALS:
        uris = re.findall(rf"\bserial={serial}\b[^\n]*\[(usb:\d+\.\d+\.\d+)\]", discovery.stdout)
        matches = [path.parent for path in USB_DEVICES.glob("*/serial") if path.read_text().strip() == serial]
        if len(uris) != 1 or len(matches) != 1:
            raise RuntimeError(f"Expected one USB IIO context and one sysfs match for {serial}")
        uri, = uris
        device, = matches
        bus, address, interface = map(int, uri.removeprefix("usb:").split("."))
        if (bus, address) != tuple(int((device / name).read_text()) for name in ("busnum", "devnum")):
            raise RuntimeError(f"Inconsistent USB paths for {serial}")
        endpoints = {}
        for child in USB_DEVICES.glob(f"{device.name}:*"):
            for ep in child.glob("ep_*"):
                address_hex = (ep / "bEndpointAddress").read_text().strip()
                endpoints[f"{child.name}/{address_hex}"] = {
                    field: (ep / field).read_text().strip() for field in ("direction", "type", "wMaxPacketSize")
                }
        bindings[serial] = uri
        devices[serial] = dict(uri=uri, sysfs=str(device.resolve()), interface=interface,
                               usbfs=f"/dev/bus/usb/{bus:03d}/{address:03d}", endpoints=endpoints)
    save(Path(f"raw/usb_devices_{phase}.json"), devices)
    binding_path = Path("probes/radio_bindings.json")
    if phase == "before":
        save(binding_path, bindings)
    elif json.loads(binding_path.read_text()) != bindings or json.loads(Path("raw/usb_devices_before.json").read_text()) != devices:
        raise RuntimeError("USB topology changed during the experiment")


if __name__ == "__main__":
    main()
