# Repeat the live Pi comparison

Run on a Pi 5 with the original two dual-RX Plutos, ordinary USB IIO and the pinned firmware. The frozen reader checks the two radio serials and firmware versions. Use the qualified SPF Python environment with Python 3.11 or later, PyADI IIO, libiio 0.24, and the repository's model dependencies. The watchdog reads Pi host counters through `vcgencmd` and Linux `/proc`.

Provide these inputs from the qualified run:

- The model bundle containing `input/capture.yaml`, `model/config.yml`, `model/checkpoint_e1_s100000.pth` and `reference/native.json`. The runner verifies the bundle hashes.
- The promoted SPF source directory containing `spf/__init__.py`. The runner verifies the renderer file hashes and checks that Python loaded SPF from this directory. The published branch includes the pinned renderer files.
- A JSON object mapping the pinned serials to their current `usb:` addresses. The [admission radio discovery](../pi_admission_4hz/probes/discover_radios.py) shows how to resolve them. Give the run exclusive access to both receivers.

From the repository root, set `SPF_PYTHON` to the interpreter in the Pi environment or activate that environment before running:

```sh
bash benchmarks/pi_gc_freeze_4hz/pi/run_portable.sh "$bundle" "$source_tree" "$bindings" "$new_output_dir"
```

The launcher runs collect-only, then collect-plus-freeze, with a fresh process and cache directory for each. Set `SPF_CACHE_SEED` to the qualified cache seed directory to start each arm from a copy of that seed. Each arm drains eight warmup pairs before measuring 7,200 opportunities at 4 Hz, on CPUs 0–3 at nice +19. The watchdog saves a monitor TSV and process log per arm. The launcher checks the ordinary four-block queue depth before and after the two one-block runs.

The historical Pi driver also compared host and radio state to saved earlier runs and verified the fingerprints of prior job directories. Those checks require the original Pi jobs. This launcher writes fresh measurements under the supplied output directory. The compact evidence verifier in this package reads the published measurements.
