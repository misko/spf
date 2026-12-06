"""Exercise the production live command against two loopback IIO servers."""

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import runpy
from socketserver import StreamRequestHandler, ThreadingTCPServer
import sys
from threading import Thread
from unittest.mock import patch
from xml.sax.saxutils import escape

import adi
import iio
import numpy as np
import yaml
import zarr


SAMPLES = 524_288
BUFFER_BYTES = SAMPLES * 8
CONTEXT_DTD = """<!DOCTYPE context [
<!ELEMENT context (context-attribute*,device+)>
<!ATTLIST context name CDATA #REQUIRED version-major CDATA #REQUIRED
    version-minor CDATA #REQUIRED version-git CDATA #REQUIRED>
<!ELEMENT context-attribute EMPTY>
<!ATTLIST context-attribute name CDATA #REQUIRED value CDATA #REQUIRED>
<!ELEMENT device (channel*,attribute*,debug-attribute*,buffer-attribute*)>
<!ATTLIST device id CDATA #REQUIRED name CDATA #REQUIRED>
<!ELEMENT channel (scan-element?,attribute*)>
<!ATTLIST channel id CDATA #REQUIRED type (input|output) #REQUIRED>
<!ELEMENT scan-element EMPTY>
<!ATTLIST scan-element index CDATA #REQUIRED format CDATA #REQUIRED>
<!ELEMENT attribute EMPTY>
<!ATTLIST attribute name CDATA #REQUIRED filename CDATA #IMPLIED>
<!ELEMENT debug-attribute EMPTY>
<!ATTLIST debug-attribute name CDATA #REQUIRED>
<!ELEMENT buffer-attribute EMPTY>
<!ATTLIST buffer-attribute name CDATA #REQUIRED>
]>"""


def attrs(names):
    return "".join(f'<attribute name="{name}" filename="{name}"/>' for name in names)


def channel(name, direction, attributes):
    return f'<channel id="{name}" type="{direction}">{attrs(attributes)}</channel>'


def context_xml(serial, firmware):
    scan_channels = "".join(
        f'<channel id="voltage{lane}" type="input">'
        f'<scan-element index="{lane}" format="le:S12/16&gt;&gt;0"/></channel>'
        for lane in range(4)
    )
    receive = ("sampling_frequency", "rf_bandwidth", "gain_control_mode", "hardwaregain", "rssi")
    phy_channels = "".join(channel(f"voltage{lane}", "input", receive) for lane in range(2))
    phy_channels += "".join(channel(f"voltage{lane}", "output", ("hardwaregain",)) for lane in range(2))
    phy_channels += "".join(channel(f"altvoltage{lane}", "output", ("frequency", "powerdown")) for lane in range(2))
    phy_channels += channel("out", "input", ("voltage_filter_fir_en",))
    return (
        '<?xml version="1.0" encoding="utf-8"?>' + CONTEXT_DTD
        + '<context name="spf-loopback" version-major="0" version-minor="24" version-git="fixture">'
        + f'<context-attribute name="hw_serial" value="{escape(serial)}"/>'
        + f'<context-attribute name="fw_version" value="{escape(firmware)}"/>'
        + f'<device id="iio:device0" name="cf-ad9361-lpc">{scan_channels}'
        + '<buffer-attribute name="data_available"/></device>'
        + f'<device id="iio:device1" name="ad9361-phy">{phy_channels}'
        + attrs(("filter_fir_config", "rx_path_rates"))
        + '<debug-attribute name="adi,rx1-rx2-phase-inversion-enable"/>'
        + '<debug-attribute name="adi,2rx-2tx-mode-enable"/></device>'
        + '<device id="iio:device2" name="cf-ad9361-dds-core-lpc">'
        + channel("altvoltage0", "output", ("raw",)) + '</device></context>'
    ).encode()


class IIOFixtureRequest(StreamRequestHandler):
    def handle(self):
        server = self.server
        for line in self.rfile:
            command = line.decode("ascii").split()
            if not command:
                continue
            verb = command[0]
            server.commands[verb] += 1
            if verb == "PRINT":
                xml = server.context_xml
                self.wfile.write(f"{len(xml)}\n".encode() + xml + b"\n")
            elif verb in ("OPEN", "CLOSE", "TIMEOUT") or (
                verb == "SET" and command[1:3] == ["iio:device0", "BUFFERS_COUNT"] and command[3] in ("1", "4")
            ):
                server.control_commands.append(command)
                self.wfile.write(b"0\n")
            elif verb == "READBUF":
                if int(command[2]) != BUFFER_BYTES or server.next_frame == len(server.frames):
                    server.unexpected.append(command)
                    self.wfile.write(b"-22\n")
                    continue
                frame = server.frames[server.next_frame]
                server.next_frame += 1
                self.wfile.write(f"{BUFFER_BYTES}\n0000000f\n".encode())
                self.wfile.write(frame)
            elif verb == "READ":
                value = server.read_attribute(command)
                if value is None:
                    server.unexpected.append(command)
                    self.wfile.write(b"-22\n")
                else:
                    encoded = str(value).encode()
                    self.wfile.write(f"{len(encoded)}\n".encode() + encoded + b"\n")
            elif verb == "EXIT":
                return
            else:
                server.unexpected.append(command)
                self.wfile.write(b"-22\n")


class RadioFixture(ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, spec, frames, rssis, gains):
        super().__init__(("127.0.0.1", 0), IIOFixtureRequest)
        self.context_xml = context_xml(spec["hardware-serial"], spec["firmware-version"])
        self.frames = frames
        self.rssis = rssis
        self.gains = gains
        self.next_frame = 0
        self.commands = Counter()
        self.control_commands = []
        self.unexpected = []
        self.values = {
            "sampling_frequency": spec["f-sampling"], "rf_bandwidth": spec["bandwidth"],
            "gain_control_mode": "fast_attack", "frequency": spec["f-carrier"], "powerdown": 0,
            "voltage_filter_fir_en": 0, "adi,rx1-rx2-phase-inversion-enable": 0, "adi,2rx-2tx-mode-enable": 1,
            "filter_fir_config": "RX 3 GAIN 0 DEC 1", "rx_path_rates": "fixture", "raw": 0,
            "data_available": 0,
        }

    def read_attribute(self, command):
        name = command[-1]
        if name == "hardwaregain" and "OUTPUT" in command:
            return "-89.750000 dB"
        if name in ("rssi", "hardwaregain"):
            lane = int(command[-2][-1])
            table = self.rssis if name == "rssi" else self.gains
            return f"{table[max(self.next_frame - 1, 0), lane]:.6f} dB"
        return self.values.get(name)

    @property
    def context_uri(self):
        return f"ip:127.0.0.1:{self.server_address[1]}"

    @contextmanager
    def serving(self):
        with self:
            thread = Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            thread.start()
            try:
                yield self
            finally:
                self.shutdown()
                thread.join()

    def evidence(self):
        return dict(commands=dict(self.commands), control_commands=self.control_commands,
                    unexpected=self.unexpected, completed_refills=self.next_frame)


def read_frames(radio, count):
    payloads, digests = [], []
    words = np.empty((SAMPLES, 4), dtype="<i2")
    for index in range(count):
        iq = radio["signal_matrix"][index]
        words[:, ::2] = iq.real.T
        words[:, 1::2] = iq.imag.T
        if not (np.array_equal(words[:, ::2], iq.real.T) and np.array_equal(words[:, 1::2], iq.imag.T)
                and words.min() >= -2048 and words.max() <= 2047):
            raise ValueError(f"Archive row {index} cannot be represented losslessly as Pluto CS16")
        payloads.append(words.tobytes())
        digests.append(sha256(iq.tobytes()).hexdigest())
    return payloads, radio["rssis"][:count], radio["gains"][:count], digests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--radio-config", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--fixture-pairs", type=int, required=True)
    parser.add_argument("live_options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.live_options or args.live_options[0] != "--":
        parser.error("Put -- before the production live options")
    config = yaml.safe_load(args.radio_config.read_text())
    with (zarr.LMDBStore(str(args.archive), readonly=True, lock=False) as store, ExitStack() as stack):
        archive = zarr.open_group(store, mode="r")
        endpoints, radios, iq_sha256 = {}, [], []
        for index, spec in enumerate(config["receivers"]):
            frames, rssis, gains, digests = read_frames(archive[f"receivers/r{index}"], args.fixture_pairs)
            radio = stack.enter_context(RadioFixture(spec, frames, rssis, gains).serving())
            uri = spec["receiver-uri"].removeprefix("pluto://")
            endpoints[uri] = radio.context_uri
            radios.append(radio)
            iq_sha256.append(digests)

        open_ad9361 = adi.ad9361

        def connect_to_fixture(uri):
            return open_ad9361(uri=endpoints[uri])

        options = ["spf.pi_inference", "live", "--radio-config", str(args.radio_config), *args.live_options[1:]]
        try:
            with patch.object(adi, "ad9361", side_effect=connect_to_fixture), patch.object(sys, "argv", options):
                runpy.run_module("spf.pi_inference", run_name="__main__")
        finally:
            evidence = {"transport": "libiio TCP loopback on 127.0.0.1", "libiio": iio.version,
                        "samples_per_channel": SAMPLES, "expected_iq_sha256": iq_sha256,
                        "radios": [radio.evidence() for radio in radios]}
            args.evidence.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
