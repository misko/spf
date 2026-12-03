"""Audit the old and current Pi inference paths on the same 80 recorded pairs."""

import argparse
from dataclasses import fields
import gc
from hashlib import file_digest, sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch


CASES = ("original", "stock", "freeze")
WARMUP = 8
MEASURED = 72
COMPONENTS = {
    "replay": "ed717841a39d97d4515eeb2a8ec143d785acd8d912cba29221104a0cc9e56664",
    "snapshot": "d34478965d16b40fcbc94777aee8b60fa949b90a8ec6340d88ff2995c5c024ea",
    "collector": "8cdad708d862e97ebf0675c167d9904472dfca2e55d04d2f5a2f9e27104730f4",
    "trim": "48a2f0ffef174f0bc4d70dbc00731ab5f01411b42dd14f8781005a8a91745a3d",
    "gc-adapter": "18ef288d2d417844bce03a25b7e92e5007e97a40fc03a9b7a820ad568fd40bf6",
}
ORIGINAL_DSP = {
    "segmentation.py": "39fb42a1aac083546cbc185ebe308f59c251659efdd125b41ac10f3d690826a5",
    "windowed_preprocessing.py": "ef6ee060712a95c8467cd8055f9df6d540950f34ea2aba4ece009cc366172a43",
}
COMMON_CORE = (
    "spf/data_collector.py",
    "spf/dataset/spf_dataset.py",
    "spf/dataset/spf_nn_dataset_wrapper.py",
    "spf/filters/filters.py",
    "spf/filters/particle_dual_radio_nn_filter.py",
    "spf/filters/resample.py",
    "spf/rf.py",
)
ARCHIVE_MANIFEST = "859791282aee8ae110c0c17927ec4a7924ba97402f585f912be5feebd29128c2"
OMISSIONS = ("avg_phase_diff", "iq_power_dbfs")


def file_hash(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_hash(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def digest(value):
    if value is None:
        return ["NoneType"]
    kind = f"{type(value).__module__}.{type(value).__qualname__}"
    array = np.asarray(value.detach().numpy() if isinstance(value, torch.Tensor) else value)
    if array.dtype.hasobject:
        raise TypeError(f"Unsupported audit field {kind}")
    return [kind, str(array.dtype), list(array.shape), sha256(array.tobytes()).hexdigest()]


def load_component(name, path):
    if file_hash(path) != COMPONENTS[name]:
        raise RuntimeError(f"The archived {name} component hash changed")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, required=True)
    paths = (*COMPONENTS, "admission", "qualified", "handoff", "bundle", "source", "out")
    for name in paths:
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).resolve())
    args = parser.parse_args()
    hostname = os.uname().nodename
    if hostname.split(".")[0] != "pispf01":
        parser.error("Run the recorded comparison on pispf01")
    if file_hash(args.bundle / "reference/native.npz") != ARCHIVE_MANIFEST:
        raise RuntimeError("Archive frame manifest changed")
    for name in COMPONENTS:
        if file_hash(getattr(args, name.replace("-", "_"))) != COMPONENTS[name]:
            raise RuntimeError(f"The archived {name} component hash changed")

    original = args.case == "original"
    optimized = args.case == "freeze"
    replay = load_component("replay", args.replay)
    gc_adapter = load_component("gc-adapter", args.gc_adapter)
    trim = load_component("trim", args.trim)
    trial = gc_adapter.GcTrial("freeze") if optimized else None
    raw_metadata = [{}, {}]
    capture_addresses = [{}, {}]
    renderer_calls = [[], []]
    stock_boundaries = {}
    trim_events = []
    pf_trace = []
    load = replay.load
    install = replay.installed_sources

    def load_source(name, path):
        module = load(name, path)
        if original and name == "frozen_admission_live":
            # Use the independently frozen original DSP tree with the same audit runner.
            module.PROMOTED_SOURCE = ORIGINAL_DSP
        return module

    class Receiver(replay.FixtureReceiver):
        def __init__(self, source, archive, live, handoff, prepare, raw):
            super().__init__(source, archive, live, handoff, prepare, raw)
            if prepare is not None:
                def retain_statistics(*params):
                    snapshot, timing = prepare(*params)
                    self.inference_statistics = {name: getattr(snapshot, name) for name in OMISSIONS}
                    return snapshot, timing

                self.prepare = retain_statistics
            for index, _, snapshot in self.snapshots:
                archived = {key: digest(column[index]) for key, column in source.metadata.items()}
                incoming = {field.name: digest(getattr(snapshot, field.name))
                            for field in fields(snapshot) if field.name != "signal_matrix"}
                incoming["heading"] = digest(snapshot.heading)
                raw_metadata[self.ridx][index] = dict(archive=archived, snapshot=incoming)

        def capture(self):
            snapshot, record = super().capture()
            if not original:
                for name, value in self.inference_statistics.items():
                    setattr(snapshot, name, value)
            timestamp = float(snapshot.system_timestamp)
            if timestamp in capture_addresses[self.ridx]:
                raise RuntimeError("Duplicate archive timestamp within a receiver")
            capture_addresses[self.ridx][timestamp] = (record["source_index"], snapshot.signal_matrix.ctypes.data)
            return snapshot, record

    def install_audit(options, stack):
        options.hz = 2 if original else 4
        live, archive, handoff, hashes = install(options, stack)
        hashes.update({name: file_hash(args.source / name) for name in COMMON_CORE})
        hashes.update({f"component/{name}": value for name, value in COMPONENTS.items()})
        benchmark = live.benchmark
        estimator = live.filters.estimate_angular_dim0
        resampler = live.filters.resample_from_index
        active = {}

        class AuditedFilter(live.PFSingleThetaDualRadioNN):
            def observation(self, index):
                active.clear()
                observation = super().observation(index)
                active.update(index=index, filter=self, observation=digest(observation), ancestors=None)
                return observation

        def resample(particles, weights, indexes):
            active["ancestors"] = digest(indexes)
            return resampler(particles, weights, indexes)

        def estimate(particles, weights):
            mean, variance = estimator(particles, weights)
            pf = active["filter"]
            if pf.particles is not particles or pf.weights is not weights or active["index"] != len(pf_trace):
                raise RuntimeError("PF audit drifted from the real filter or frame ID")
            pf_trace.append(dict(
                observation=active["observation"], ancestors=active["ancestors"],
                particles=digest(particles), weights=digest(weights), mean=digest(mean),
                variance=digest(variance), torch_rng=digest(pf.generator.get_state()),
                numpy_rng=json_hash(pf.np_rng.bit_generator.state),
            ))
            return mean, variance

        class Window(live.Window):
            def start(self):
                if not optimized and self.name == "measured":
                    stock_boundaries["before_measured"] = gc_adapter.gc_state()
                super().start()

            def claim(self, frame):
                pair = super().claim(frame)
                if optimized and pair is not None:
                    pair.gate = SimpleNamespace(emit=lambda event, **kwargs: trim_events.append(
                        dict(event=event, capture_id=pair.capture_id, epoch=self.name, **kwargs)
                    ))
                return pair

            def complete(self, pair):
                super().complete(pair)
                pair.results.clear()

            def close(self, error=None):
                super().close(error)
                if not optimized:
                    stock_boundaries[f"after_{self.name}"] = gc_adapter.gc_state()

        window = Window
        if optimized:
            window = trial.window_type(trim.trimmed_window(window, trim.PeriodicTrim()))
        stack.enter_context(patch.object(live, "Window", window))
        stack.enter_context(patch.object(live, "PFSingleThetaDualRadioNN", AuditedFilter))
        stack.enter_context(patch.object(live.filters, "estimate_angular_dim0", estimate))
        stack.enter_context(patch.object(live.filters, "resample_from_index", resample))
        collector = load_component("collector", args.collector)

        def audited_benchmark(options, config, dataset, model, receivers):
            saved_render = dataset.render_session

            def render(ridx, data):
                timestamp = float(data["system_timestamp"])
                index, original_address = capture_addresses[ridx][timestamp]
                same_iq = np.asarray(data["signal_matrix"]).ctypes.data == original_address
                renderer_calls[ridx].append(dict(source_index=index, shared_iq=bool(same_iq)))
                return saved_render(ridx, data)

            def observe_model(_model, inputs, outputs):
                model_trace.append((
                    {key: digest(value) for key, value in inputs[0].items()},
                    {key: digest(outputs[key]) for key in ("single", "paired")},
                ))

            def perform(*params):
                with patch.object(dataset, "render_session", render):
                    return benchmark(*params)

            hook = model.model.register_forward_hook(observe_model)
            run = collector.with_owned_iq_collector(live, perform) if optimized else perform
            # Let the unchanged collector guard see the real synchronous renderer.
            del dataset.render_session
            model_trace = []
            try:
                summary = run(options, config, dataset, model, receivers)
            finally:
                dataset.render_session = saved_render
                hook.remove()
            summary["audit_model_tensors"] = model_trace
            return summary

        stack.enter_context(patch.object(live, "benchmark", audited_benchmark))
        return live, archive, handoff, hashes

    run_args = [
        sys.argv[0], "--out", str(args.out), "--warmup", str(WARMUP), "--ticks", str(MEASURED),
        "--hz", "4", "--stage", "ready" if original else "inference", "--snapshot", str(args.snapshot),
    ]
    for name in ("admission", "qualified", "handoff", "bundle", "source"):
        run_args.extend((f"--{name}", str(getattr(args, name))))
    try:
        with (
            patch.object(replay, "load", load_source), patch.object(replay, "installed_sources", install_audit),
            patch.object(replay, "FixtureReceiver", Receiver), patch.object(sys, "argv", run_args),
        ):
            replay.main()
    finally:
        if trial is not None:
            trial.end_measured()

    if trial is not None:
        trial.write(args.out / "gc_freeze.json", True)
    names = [
        "summary.json", "frames.jsonl", "rendered_fields.json", "admission_events.jsonl",
        "opportunities.jsonl", "windows.json",
    ]
    if optimized:
        names.append("gc_freeze.json")
    (args.out / "audit.json").write_text(json.dumps(dict(
        case=args.case, host=hostname, python=sys.version, runner_sha256=file_hash(Path(__file__)),
        files={name: file_hash(args.out / name) for name in names}, raw_metadata=raw_metadata,
        renderer_calls=renderer_calls, pf_trace=pf_trace, trim_events=trim_events,
        stock_boundaries=stock_boundaries, auto_gc_enabled_at_exit=gc.isenabled(),
        frozen_objects_at_exit=gc.get_freeze_count(),
    ), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
