"""Replay the complete RO3 sequence through both CPU inference paths."""

import argparse
from collections import Counter
from contextlib import ExitStack
import gc
import gzip
from hashlib import file_digest, sha256
from importlib.util import module_from_spec, spec_from_file_location
from itertools import zip_longest
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
BENCHMARKS = HERE.parents[1]
ROOT = BENCHMARKS.parent
MODEL_HASHES = {
    "config.yml": "c15bb160218b80c73a653cc7852e578006353a8f770b907e94c0e20b9c15515f",
    "checkpoint_e1_s100000.pth": "8cc9e0e398ee3cc1f01202e27888ba0ef8be684ac8d079e94983186d99c31564",
}
FULL_PAIRS = 684
WARMUP_PAIRS = 8
PARTICLES = 32768
SEED = 0
ARCHIVE_GEOMETRY = {"rx_theta_in_pis": "rx_theta_in_pis", "rx_spacing": "rx_spacing",
                    "rx_lo": "lo", "rx_bandwidth": "rf_bandwidth"}


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def load_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_dsp(arm):
    import spf.dataset

    promotion = BENCHMARKS / "pi_dsp_promotion"
    identity = json.loads((promotion / "results/source_identity.json").read_text())["overlay"]
    if arm == "stock":
        for name in ("windowed_preprocessing", "segmentation"):
            full_name = f"spf.dataset.{name}"
            check(full_name not in sys.modules, f"DSP loaded before reference selection: {full_name}")
            original = promotion / "verification" / f"original_{name}.py"
            check(sha(original) == identity[f"spf/dataset/{name}.py"]["baseline"], f"Stock {name} changed")
            setattr(spf.dataset, name, load_module(full_name, original))
    from spf.dataset import segmentation, windowed_preprocessing

    actual = {module.__name__.rsplit(".", 1)[-1] + ".py": sha(Path(module.__file__))
              for module in (segmentation, windowed_preprocessing)}
    side = "baseline" if arm == "stock" else "promoted"
    check(all(digest == identity[f"spf/dataset/{name}"][side] for name, digest in actual.items()),
          f"Unexpected loaded {arm} DSP")
    return segmentation, windowed_preprocessing, actual


def replay(args):
    import numba
    import numpy as np
    import torch
    import yaml

    sys.path.insert(0, str(ROOT))
    segmentation, windowed, dsp_hashes = load_dsp(args.arm)
    oneblock = BENCHMARKS / "pi_oneblock_4hz"
    sys.path.insert(0, str(oneblock / "cpu"))
    sys.path.insert(0, str(BENCHMARKS / "pi_admission_4hz/probes"))
    from queue_adapter import open_dataset
    import snapshot
    from collector import owned_iq_collector_type
    from spf.data_collector import DataSnapshotV7, DroneDataCollectorRawV7
    from spf.dataset import spf_dataset
    from spf.dataset.spf_nn_dataset_wrapper import v5spfdataset_nn_wrapper
    from spf.filters import filters
    from spf.filters.particle_dual_radio_nn_filter import PFSingleThetaDualRadioNN
    from spf.rf import get_avg_phase_fast2
    from spf.scripts.zarr_utils import zarr_open_from_lmdb_store_cm
    from spf.sdrpluto.sdr_controller import _legacy_rx_buffer, rx_config_from_receiver_yaml

    optimized = args.arm == "optimized"
    stock = load_module("replay_stock_snapshot", BENCHMARKS / "pi_handoff_4hz/runner/run.py")
    gc_runner = load_module("replay_gc_policy", HERE.parent / "runner/run_gc_freeze.py")
    trim_runner = load_module("replay_trim_policy", oneblock / "runner/run_trim.py")
    trial = gc_runner.GcTrial("freeze") if optimized else None
    trim = trim_runner.PeriodicTrim() if optimized else None
    trim_calls = []
    runner = SimpleNamespace(DataSnapshotV7=DataSnapshotV7, _legacy_rx_buffer=_legacy_rx_buffer,
                             get_avg_phase_fast2=get_avg_phase_fast2,
                             digest=lambda array: sha256(memoryview(array).cast("B")).hexdigest())
    check(spf_dataset.segment_session is segmentation.segment_session, "Renderer resolved a different DSP module")
    for name, expected in MODEL_HASHES.items():
        check(sha(args.model / name) == expected, f"Frozen model {name} changed")

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    numba.set_num_threads(2)
    configs = [rx_config_from_receiver_yaml(receiver) for receiver in
               yaml.safe_load(args.capture_yaml.read_text())["receivers"]]
    with np.load(args.manifest, allow_pickle=False) as manifest:
        indices, timestamps, iq_sha = (manifest[key] for key in ("source_indices", "source_timestamps", "iq_sha256"))
        manifest_pairs = len(manifest["frame_indices"])
        check(args.pairs <= manifest_pairs <= FULL_PAIRS
              and all(array.shape == (manifest_pairs, 2) for array in (indices, timestamps, iq_sha)),
              f"Expected {args.pairs} to {FULL_PAIRS} paired rows in the capture manifest")
        np.testing.assert_array_equal(manifest["frame_indices"], np.arange(manifest_pairs))
    check((indices >= 0).all() and (np.diff(indices, axis=0) > 0).all(), "Source rows must be unique and ordered")

    def digest(value):
        if value is None:
            return None
        array = np.asarray(value.detach().numpy() if isinstance(value, torch.Tensor) else value)
        check(not array.dtype.hasobject, f"Cannot hash {type(value)}")
        return [array.dtype.str, list(array.shape), sha256(array.tobytes()).hexdigest()]

    def mapping_digest(mapping):
        payload = {key: digest(value) for key, value in mapping.items()}
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    counters = Counter()
    row = {}
    source_iq = None
    estimate = filters.estimate_angular_dim0
    resample = filters.systematic_resample
    detrend_name = "detrend_window_signal" if optimized else "detrend_np"
    detrend = getattr(segmentation, detrend_name)
    fused_windows = segmentation.windowed_beamformer_and_stats

    def capture_detrend(*values):
        result = detrend(*values)
        row["detrended_iq"].append(digest(result))
        return result

    def capture_windows(*values):
        beam, stats = fused_windows(*values)
        row["raw_window_features"].append([digest(beam), digest(stats)])
        return beam, stats

    def count_numba_detrend(actual):
        def counted(*values):
            counters["numba_detrend"] += 1
            return actual(*values)
        return counted

    def capture_forward(_model, inputs, heads):
        check("model_inputs" not in row, f"Extra forward at {row['frame']}")
        row["model_inputs"] = mapping_digest(inputs[0])
        row["heads"] = {key: digest(heatmap) for key, heatmap in heads.items()}

    def capture_resample(weights, **options):
        check("ancestors" not in row, f"Extra resampling at {row['frame']}")
        ancestors = resample(weights, **options)
        row["ancestors"] = digest(ancestors)
        counters["resamplings"] += 1
        return ancestors

    started = monotonic()
    trace_path = args.out / f"{args.arm}.jsonl.gz"
    with (ExitStack() as stack, gzip.open(trace_path, "xt", compresslevel=3) as trace,
          zarr_open_from_lmdb_store_cm(str(args.archive), mode="r", readahead=True) as archive):
        dataset = stack.enter_context(open_dataset(
            "thread", yaml_fn=str(args.capture_yaml), nthetas=65, gpu=False, paired=True,
            skip_fields=["signal_matrix", *spf_dataset.training_only_keys], vehicle_type="rover",
            skip_segmentation=True, skip_detrend=False, max_store_size=3,
        ))
        steering = [digest(array) for array in dataset.steering_vectors]
        collector_cls = owned_iq_collector_type(DroneDataCollectorRawV7, dataset) if optimized else DroneDataCollectorRawV7
        collector = collector_cls.__new__(collector_cls)
        collector.yaml_config = dataset.yaml_config
        collector.data_filename = None
        collector.realtime_v5inf = dataset
        wrapper = v5spfdataset_nn_wrapper(dataset, str(args.model / "config.yml"),
                                        str(args.model / "checkpoint_e1_s100000.pth"), None,
                                        device="cpu", v4=False, absolute=True)
        check(set(wrapper.keys_to_get).isdisjoint(snapshot.ARCHIVE_STATISTICS), "Model uses an omitted archive statistic")
        radios = [archive[f"receivers/r{radio}"] for radio in range(2)]
        source_columns = [{key: radio[key][:] for key in ("system_timestamp", "rssis", "gains", "heading", "gps_long",
                           "gps_lat", "gps_timestamp", *ARCHIVE_GEOMETRY)} for radio in radios]
        iq_arrays = [radio["signal_matrix"] for radio in radios]
        render = dataset.render_session

        def capture_render(radio, raw):
            check(np.shares_memory(raw["signal_matrix"], source_iq) == optimized,
                  f"Unexpected renderer input ownership at frame {row['frame']}, radio {radio}")
            rendered = render(radio, raw)
            row["rendered"].append(mapping_digest({key: value for key, value in rendered.items()
                                                   if key not in (*snapshot.ARCHIVE_STATISTICS, "signal_matrix")}))
            row["rendered_features"].append({key: digest(rendered[key]) for key in
                                             ("windowed_beamformer", "all_windows_stats")})
            return rendered

        def observe(frame):
            nonlocal row, source_iq
            row = dict(frame=frame, source=[], rendered=[], rendered_features=[], detrended_iq=[], raw_window_features=[])
            for radio, index in enumerate(indices[frame]):
                metadata = {key: values[index] for key, values in source_columns[radio].items()}
                timestamp = float(metadata["system_timestamp"])
                check(timestamp > 0 and timestamp == timestamps[frame, radio], f"Source timestamp mismatch at pair {frame}")
                config = configs[radio]
                check(all(metadata[key] == getattr(config, attr) for key, attr in ARCHIVE_GEOMETRY.items()),
                      f"Capture YAML or source geometry mismatch at frame {frame}, receiver {radio}")
                matrix = np.array(iq_arrays[radio][index], copy=True, order="C")
                expected_hash = iq_sha[frame, radio]
                check(runner.digest(matrix) == expected_hash, f"Source IQ mismatch at frame {frame}, receiver {radio}")
                rssi_gain = tuple(np.concatenate((metadata["rssis"], metadata["gains"])))
                capture = stock.DecodedCapture(matrix, rssi_gain, 0, 0, timestamp, 0)
                if optimized:
                    prepared, audit = snapshot.prepare_snapshot(runner, capture, config, radio, mode="inference")
                else:
                    prepared, audit = stock.prepare_snapshot(runner, capture, config, radio)
                check((prepared.signal_matrix is matrix) == optimized and audit["iq_sha256"] == expected_hash,
                      f"Unexpected preparation ownership or IQ at frame {frame}, receiver {radio}")
                check(all((getattr(prepared, name) is None) == optimized for name in snapshot.ARCHIVE_STATISTICS),
                      f"Unexpected archive statistics at frame {frame}, receiver {radio}")
                pose = dict(heading=float(metadata["heading"]),
                            gps=(float(metadata["gps_long"]), float(metadata["gps_lat"])),
                            gps_time=float(metadata["gps_timestamp"]))
                collector.position_controller = SimpleNamespace(get_position_bearing_and_time=lambda: pose)
                source_iq = prepared.signal_matrix
                collector.write_to_record_matrix(radio, frame, prepared)
                check(runner.digest(matrix) == expected_hash, f"Renderer changed input IQ at frame {frame}, receiver {radio}")
                row["source"].append(dict(index=int(index), sha256=str(expected_hash), metadata=mapping_digest(metadata)))
                source_iq = None
            observations = wrapper.get_inference_for_idx(frame)
            check(all("signal_matrix" not in observation for observation in observations), "Raw IQ escaped the renderer")
            row["north_likelihoods"] = [mapping_digest({key: result[key] for key in ("single", "paired")})
                                        for result in observations]
            return observations

        def capture_estimate(particles, weights):
            mean, variance = estimate(particles, weights)
            row["estimate"] = digest(mean), digest(variance)
            row["particles_and_weights"] = digest(particles), digest(weights)
            check({"single", "paired"} <= row["heads"].keys() and all(len(row[key]) == 2 for key in
                  ("source", "detrended_iq", "raw_window_features", "rendered", "north_likelihoods")),
                  f"Incomplete inference or DSP trace at frame {row['frame']}")
            trace.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
            completed = row["frame"] + 1
            if optimized and completed == WARMUP_PAIRS:
                trial.data["warmup"] = {"completed": completed, "drained_ns": gc_runner.monotonic_ns()}
                trial.normalize_after_warmup()
                trial.begin_measured()
            if optimized and completed > WARMUP_PAIRS:
                call = trim.after_completion(completed - WARMUP_PAIRS)
                if call is not None:
                    trim_calls.append(completed - WARMUP_PAIRS)
            if completed == WARMUP_PAIRS or completed % 32 == 0 or completed == args.pairs:
                print(f"{args.arm} {completed}/{args.pairs} ({monotonic() - started:.1f}s)", flush=True)
            return mean, variance

        stack.enter_context(patch.object(dataset, "render_session", capture_render))
        stack.enter_context(patch.object(segmentation, detrend_name, capture_detrend))
        stack.enter_context(patch.object(segmentation, "windowed_beamformer_and_stats", capture_windows))
        stack.enter_context(patch.object(filters, "estimate_angular_dim0", capture_estimate))
        stack.enter_context(patch.object(filters, "systematic_resample", capture_resample))
        stack.callback(wrapper.model.register_forward_hook(capture_forward).remove)
        if optimized:
            stack.enter_context(patch.object(windowed, "_detrend_numba_workspace",
                                             count_numba_detrend(windowed._detrend_numba_workspace)))
        pf = PFSingleThetaDualRadioNN(SimpleNamespace(absolute=True, get_inference_for_idx=observe))
        try:
            trajectory = pf.trajectory(mean=torch.tensor([[0.0, 0.0]]), std=torch.tensor([[20.0, 0.1]]),
                                       N=PARTICLES, seed=SEED, noise_std=torch.tensor([[0.075, 0.001]]), steps=args.pairs)
        finally:
            if optimized:
                trial.end_measured()
        check(len(trajectory) == args.pairs, "Incomplete PF trajectory")

    gc_result = None
    if optimized:
        check(counters["numba_detrend"] == 2 * args.pairs, "Unexpected optimized detrend fallback")
        check(0 < trial.data["before_measured"]["freeze_count"] and gc.get_freeze_count() == 0,
              "GC policy did not freeze and clean up")
        gc_result = {"warmup_pairs": WARMUP_PAIRS, "objects_frozen": trial.data["before_measured"]["freeze_count"],
                     "collect_after_warmup": trial.data["normalization"] is not None,
                     "automatic_gc_enabled": trial.data["after_cleanup"]["enabled"],
                     "objects_frozen_after_cleanup": trial.data["after_cleanup"]["freeze_count"],
                     "trim_after_scored_pairs": trim_calls}
    write_json(args.out / f"{args.arm}.json", dict(
        arm=args.arm, architecture=platform.machine(), host=platform.node(), python=platform.python_version(),
        numpy=np.__version__, numba=numba.__version__, numba_threading_layer=numba.threading_layer(),
        torch=torch.__version__, nice=os.getpriority(os.PRIO_PROCESS, 0), pairs=args.pairs,
        checkpoint=MODEL_HASHES, manifest_sha256=sha(args.manifest), capture_yaml_sha256=sha(args.capture_yaml),
        capture_theta_in_pis=[config.rx_theta_in_pis for config in configs], steering=steering,
        archive=args.archive.name, dsp=dsp_hashes, counters=dict(counters), gc=gc_result,
        output_trace_sha256=sha(trace_path), particle_count=PARTICLES, seed=SEED,
        elapsed_seconds=round(monotonic() - started, 3),
    ))


def compare(out, pairs, verify=False):
    identities = [json.loads((out / f"{arm}.json").read_text()) for arm in ("stock", "optimized")]
    stock_identity, optimized_identity = identities
    check([identity["arm"] for identity in identities] == ["stock", "optimized"], "Replay arms changed")
    evidence = {key: identities[0][key] for key in ("manifest_sha256", "checkpoint", "capture_yaml_sha256", "archive",
                "capture_theta_in_pis", "steering", "host", "architecture", "python", "numpy", "numba", "torch",
                "nice", "particle_count", "seed", "pairs")}
    check(all(identities[1][key] == value for key, value in evidence.items()), "Replay identity differed")
    paths = [out / f"{identity['arm']}.jsonl.gz" for identity in identities]
    check(all(sha(path) == identity["output_trace_sha256"] for path, identity in zip(paths, identities, strict=True)),
          "Replay trace hash mismatch")
    exact = Counter()
    mismatches = []
    with gzip.open(paths[0], "rt") as stock, gzip.open(paths[1], "rt") as optimized:
        for frame, (left, right) in enumerate(zip_longest(stock, optimized)):
            check(left is not None and right is not None, f"Incomplete replay at frame {frame}")
            left, right = json.loads(left), json.loads(right)
            check(left.pop("frame") == right.pop("frame") == frame, f"Out of order trace at frame {frame}")
            for key in left.keys() | right.keys():
                if left.get(key) == right.get(key):
                    exact[key] += 1
                else:
                    mismatches.append(dict(frame=frame, field=key, stock=left.get(key), optimized=right.get(key)))
    for key in ("source", "detrended_iq", "raw_window_features", "rendered", "model_inputs", "heads",
                "north_likelihoods", "estimate", "particles_and_weights"):
        check(exact[key] + sum(problem["field"] == key for problem in mismatches) == pairs,
              f"Incomplete trace coverage for {key}")
    check(evidence["pairs"] == pairs and evidence["nice"] == 19, "Wrong replay pair count or priority")
    check(optimized_identity["counters"]["numba_detrend"] == 2 * pairs, "Optimized detrend fell back")
    policies = optimized_identity["gc"]
    check(stock_identity["gc"] is None and policies["warmup_pairs"] == WARMUP_PAIRS
          and policies["collect_after_warmup"] and policies["automatic_gc_enabled"]
          and policies["objects_frozen"] > 0 and policies["objects_frozen_after_cleanup"] == 0
          and policies["trim_after_scored_pairs"] == list(range(64, pairs - WARMUP_PAIRS + 1, 64)),
          "Unexpected freeze or trim policy record")
    if not mismatches:
        check(all(identity["counters"].get("resamplings", 0) == exact["ancestors"] for identity in identities),
              "Replay resampling count differs from the traces")
    comparison = dict(passed=not mismatches, **evidence, matching=exact, mismatches=mismatches,
                      arm_metadata={item["arm"]: item for item in identities})
    destination = out / "comparison.json"
    if verify and destination.exists():
        check(json.loads(destination.read_text()) == comparison, "Published comparison differs from the traces")
    elif not verify:
        write_json(destination, comparison)
    else:
        print(json.dumps(comparison, indent=2, sort_keys=True, allow_nan=False))
    check(not mismatches, f"Replay output differences: {len(mismatches)}. See {out / 'comparison.json'}")
    if verify and destination.exists():
        print(f"Verified exact published comparison for {pairs} pairs")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for argument in ("archive", "capture-yaml", "manifest", "model", "out"):
        parser.add_argument(f"--{argument}", type=lambda path: Path(path).resolve())
    parser.add_argument("--pairs", type=int, default=FULL_PAIRS)
    parser.add_argument("--arm", choices=("stock", "optimized"), help=argparse.SUPPRESS)
    parser.add_argument("--compare-only", action="store_true")
    args = parser.parse_args()
    check(os.getpriority(os.PRIO_PROCESS, 0) == 19, "Run this replay at nice +19")
    check(args.out is not None and WARMUP_PAIRS < args.pairs <= FULL_PAIRS, "Missing output or invalid pair count")
    if args.compare_only:
        compare(args.out, args.pairs, verify=True)
        return
    check(all(getattr(args, name) is not None for name in ("archive", "capture_yaml", "manifest", "model")),
          "Supply archive, capture YAML, historical full-capture manifest, and model paths")
    if args.arm:
        replay(args)
    else:
        args.out.mkdir(parents=True)
        scratch = args.out / "cache"
        environment = dict(os.environ, NUMBA_CACHE_DIR=str(scratch / "numba"), MPLCONFIGDIR=str(scratch / "matplotlib"),
                           XDG_CACHE_HOME=str(scratch / "xdg"))
        for arm in ("stock", "optimized"):
            subprocess.run([sys.executable, "-B", str(HERE / "replay.py"), *sys.argv[1:], "--arm", arm],
                           check=True, cwd=ROOT, env=environment)
        compare(args.out, args.pairs)


if __name__ == "__main__":
    main()
