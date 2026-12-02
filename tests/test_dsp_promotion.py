import warnings
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock

import numba
import numpy as np
import pytest

from spf.dataset import segmentation, windowed_preprocessing
from spf.rf import beamformer_given_steering_nomean_fast, precompute_steering_vectors
from spf.sdrpluto.detrend import detrend_np


N_SAMPLES = 524288
WINDOW_SIZE = 2048
N_WINDOWS = N_SAMPLES // WINDOW_SIZE
N_THETAS = 65
QUALIFIED_NUMPY = pytest.mark.skipif(
    np.__version__ not in {"2.1.3", "2.4.6"},
    reason="these NumPy releases have qualified float32 reductions",
)


@pytest.fixture(scope="module")
def live_iq():
    rng = np.random.default_rng(247)
    components = rng.integers(-32, 33, (2, N_SAMPLES, 2)).astype(np.float32)
    signal = components.view(np.complex64).reshape(2, N_SAMPLES)
    tone = np.exp(2j * np.pi * np.arange(N_SAMPLES) * 19027 / 2.4e6)
    signal[0] += 1024 * tone
    signal[1] += 946 * np.exp(-0.37j) * tone
    signal.flags.writeable = False
    return signal


@pytest.fixture(scope="module")
def edge_iq(live_iq):
    signal = live_iq.copy()
    windows = signal.reshape(2, N_WINDOWS, WINDOW_SIZE)
    windows[:, 0] = complex(-0.0, -0.0)
    windows[0, 0, :1024].imag = np.tile([-1, 1], 512)
    windows[0, 1] = 1 + 1j
    windows[1, 1] = -1 - 1j
    # Equal and opposite channels preserve beam cancellation after detrending.
    windows[0, 2].real = 0.011 + 3.7 * np.linspace(0, 1, WINDOW_SIZE)
    windows[0, 2, ::4] += 1.5
    windows[1, 2] = -windows[0, 2]
    tiny = np.finfo(np.float32).smallest_subnormal
    windows[:, 3] = 0
    windows[0, 3, 1::4] = complex(-tiny, tiny)
    windows[1, 3, ::4] = complex(tiny, -tiny)
    windows[:, 4] = 1
    windows[0, 4, [0, 7, 8, 127, 128, 1023, 1024, 2047]] = 2**24
    windows[1, 4] = -windows[0, 4]
    # Exercise both ends of the final reduction tree with severe cancellation.
    windows[0, -1, 0] = complex(2**54, -(2**54))
    windows[0, -1, -1] = -windows[0, -1, 0]
    signal.flags.writeable = False
    return signal


@pytest.fixture(scope="module")
def steering():
    rows = np.ascontiguousarray(
        precompute_steering_vectors(
            np.array([[0, 0], [0.063, 0]], dtype=np.float32),
            2.4e9,
            spacing=N_THETAS,
            offset=0.37,
        ),
        dtype=np.complex64,
    )
    rows[0] = rows[64] = 1
    rows[1] = 1
    rows[1, 1] = np.nextafter(np.float32(1), np.float32(0))
    rows[2] = rows[0]
    rows[2, 0] = complex(1, -0.0)
    rows.flags.writeable = False
    return rows


@pytest.fixture
def fused_backend():
    if numba.config.DISABLE_JIT:
        pytest.skip("fused preprocessing requires JIT")
    previous = numba.get_num_threads()
    if numba.threading_layer() not in {"omp", "tbb"}:
        pytest.skip("fused preprocessing requires a thread-safe Numba backend")
    numba.set_num_threads(1)
    try:
        with np.errstate(under="ignore", over="ignore"):
            yield
    finally:
        numba.set_num_threads(previous)


def _assert_exact(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(
        np.ascontiguousarray(actual).view(np.uint8),
        np.ascontiguousarray(expected).view(np.uint8),
    )


def _session(signal, steering, **options):
    return segmentation.segment_session(
        signal,
        **{
            **segmentation.DEFAULT_SEGMENT_ARGS,
            "steering_vectors": steering,
            "gpu": False,
            "skip_segmentation": True,
            "fast_beamformer": True,
            **options,
        },
    )


def _unexpected(*args, **kwargs):
    pytest.fail("this input must use the other preprocessing path")


@QUALIFIED_NUMPY
@pytest.mark.parametrize("iq_fixture", ["live_iq", "edge_iq"])
def test_fused_outputs_match_numpy_detrend_and_legacy_beam(
    iq_fixture, steering, fused_backend, monkeypatch, request
):
    signal = request.getfixturevalue(iq_fixture)
    signal_before = signal.tobytes()
    steering_before = steering.tobytes()
    expected_iq = detrend_np(signal)
    expected_beam = (
        beamformer_given_steering_nomean_fast(steering, expected_iq)
        .reshape(N_THETAS, N_WINDOWS, WINDOW_SIZE)
        .mean(axis=2)
        .T
    )
    _, expected_stats = segmentation.get_all_windows_stats(
        v=expected_iq, window_size=WINDOW_SIZE, stride=WINDOW_SIZE, trim=20.0
    )
    fused = segmentation.windowed_beamformer_and_stats
    captured = []

    def capture(detrended, rows, trim):
        _assert_exact(detrended, expected_iq)
        assert not np.shares_memory(detrended, signal)
        result = fused(detrended, rows, trim)
        captured.append(result)
        return result

    monkeypatch.setattr(segmentation, "windowed_beamformer_and_stats", capture)
    monkeypatch.setattr(segmentation, "detrend_np", _unexpected)
    monkeypatch.setattr(windowed_preprocessing, "detrend_np", _unexpected)
    output = _session(signal, steering)

    [(beam, stats)] = captured
    _assert_exact(beam, expected_beam)
    _assert_exact(stats, expected_stats)
    assert output.keys() == {"windowed_beamformer", "all_windows_stats"}
    _assert_exact(output["windowed_beamformer"], expected_beam.astype(np.float16)[None])
    expected_published_stats = expected_stats.astype(np.float16).T[None]
    _assert_exact(output["all_windows_stats"], expected_published_stats)
    assert signal.tobytes() == signal_before
    assert steering.tobytes() == steering_before
    if iq_fixture == "edge_iq":
        signs = np.signbit(expected_iq[0, :1024].real)
        assert signs.any() and not signs.all()
        assert beam[2, 0] == beam[2, 64] == 0 < beam[2, 1]


@QUALIFIED_NUMPY
def test_repeated_and_concurrent_preprocessing_results_own_their_data(
    live_iq, edge_iq, steering, fused_backend, monkeypatch
):
    inputs = (live_iq, edge_iq)
    initial = [signal.tobytes() for signal in inputs]
    monkeypatch.setattr(windowed_preprocessing, "detrend_np", _unexpected)

    def compute(signal):
        iq = windowed_preprocessing.detrend_window_signal(signal)
        beam, stats = windowed_preprocessing.windowed_beamformer_and_stats(
            iq, steering, 20.0
        )
        return iq, beam, stats

    expected = [compute(signal) for signal in inputs]
    barrier = Barrier(2)

    def concurrently(signal):
        with np.errstate(under="ignore", over="ignore"):
            barrier.wait(timeout=15)
            return compute(signal)

    with ThreadPoolExecutor(
        max_workers=2, initializer=numba.set_num_threads, initargs=(1,)
    ) as pool:
        outputs = tuple(pool.map(concurrently, inputs))

    for first, second in zip(*outputs):
        assert not np.shares_memory(first, second)
    for signal, before, produced, references in zip(inputs, initial, outputs, expected):
        for output, reference in zip(produced, references):
            _assert_exact(output, reference)
            assert not np.shares_memory(reference, output)
            assert not np.shares_memory(signal, output)
            assert not np.shares_memory(steering, output)
        _assert_exact(references[0], detrend_np(signal))
        assert signal.tobytes() == before


@QUALIFIED_NUMPY
def test_detrend_matches_numpy_through_the_component_limit(
    edge_iq, fused_backend, monkeypatch
):
    signal = edge_iq.copy()
    signal[:, 1024] = complex(2**100, -(2**100))
    signal[0, 1025] = -signal[0, 1024]
    monkeypatch.setattr(windowed_preprocessing, "detrend_np", _unexpected)
    actual = windowed_preprocessing.detrend_window_signal(signal)
    _assert_exact(actual, detrend_np(signal))


def _with_last_sample(signal, last):
    signal = signal.copy()
    signal[0, -1] = last
    return signal


def _unaligned(signal):
    buffer = np.empty(signal.nbytes + 1, dtype=np.uint8)
    view = np.ndarray(signal.shape, dtype=signal.dtype, buffer=buffer, offset=1)
    view[...] = signal
    return view


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda signal: signal[:, :1024].copy(), id="shape"),
        pytest.param(lambda signal: signal.astype(np.complex128), id="dtype"),
        pytest.param(lambda signal: signal[:, ::-1], id="stride"),
        pytest.param(np.asfortranarray, id="fortran"),
        pytest.param(_unaligned, id="alignment"),
        pytest.param(lambda signal: _with_last_sample(signal, np.inf), id="infinity"),
        pytest.param(lambda signal: _with_last_sample(signal, np.nan), id="nan"),
        pytest.param(
            lambda signal: _with_last_sample(signal, -(2**101)), id="overscale"
        ),
    ],
)
def test_unsupported_iq_uses_numpy_detrend(live_iq, change, monkeypatch):
    signal = change(live_iq)
    monkeypatch.setattr(windowed_preprocessing, "_detrend_numba_workspace", _unexpected)
    with np.errstate(all="ignore"):
        actual = windowed_preprocessing.detrend_window_signal(signal)
        _assert_exact(actual, detrend_np(signal))


@pytest.mark.parametrize(
    ("module", "attribute", "value"),
    [(np, "__version__", "0.0"), (numba.config, "DISABLE_JIT", 1)],
    ids=["unqualified-numpy", "jit-disabled"],
)
def test_unsupported_runtime_uses_numpy_detrend(
    live_iq, module, attribute, value, monkeypatch
):
    expected = detrend_np(live_iq)
    monkeypatch.setattr(module, attribute, value)
    monkeypatch.setattr(windowed_preprocessing, "_detrend_numba_workspace", _unexpected)
    _assert_exact(windowed_preprocessing.detrend_window_signal(live_iq), expected)


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("under", np.finfo(np.float32).smallest_subnormal),
        ("over", np.float32(2.0**126)),
        ("invalid", np.float32(np.inf)),
    ],
)
def test_numpy_detrend_diagnostics_are_preserved(setting, value, monkeypatch):
    signal = np.zeros((2, N_SAMPLES), dtype=np.complex64)
    signal[0, 1:1024] = value
    monkeypatch.setattr(windowed_preprocessing, "_detrend_numba_workspace", _unexpected)

    def observe(function):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with np.errstate(all="ignore", **{setting: "warn"}):
                result = function(signal)
        with np.errstate(all="ignore", **{setting: "raise"}):
            with pytest.raises(FloatingPointError) as exc:
                function(signal)
        diagnostics = [(item.category, str(item.message)) for item in seen]
        return result, diagnostics, str(exc.value)

    expected, reference_warnings, reference_error = observe(detrend_np)
    actual, observed_warnings, observed_error = observe(
        windowed_preprocessing.detrend_window_signal
    )
    assert reference_warnings
    assert observed_warnings == reference_warnings
    assert observed_error == reference_error
    _assert_exact(actual, expected)


def test_unsupported_window_length_keeps_numpy_assertion(monkeypatch):
    signal = np.zeros((2, 1025), dtype=np.complex64)
    monkeypatch.setattr(windowed_preprocessing, "_detrend_numba_workspace", _unexpected)
    with pytest.raises(AssertionError) as original:
        detrend_np(signal)
    with pytest.raises(AssertionError) as fallback:
        windowed_preprocessing.detrend_window_signal(signal)
    assert fallback.value.args == original.value.args


@QUALIFIED_NUMPY
@pytest.mark.parametrize("mode", ["ineligible", "out-of-range", "skip-detrend"])
def test_segment_session_routes_fallbacks(
    mode, live_iq, steering, fused_backend, monkeypatch
):
    signal = live_iq
    if mode == "ineligible":
        steering = steering.astype(np.complex128)
    elif mode == "out-of-range":
        signal = _with_last_sample(signal, 2**101)
    skip_detrend = mode == "skip-detrend"
    reference = signal if skip_detrend else detrend_np(signal)

    legacy_detrend = Mock(wraps=detrend_np)
    guarded_fallback = Mock(wraps=detrend_np)
    monkeypatch.setattr(segmentation, "detrend_np", legacy_detrend)
    monkeypatch.setattr(windowed_preprocessing, "detrend_np", guarded_fallback)
    monkeypatch.setattr(windowed_preprocessing, "_detrend_numba_workspace", _unexpected)
    monkeypatch.setattr(segmentation, "windowed_beamformer_and_stats", _unexpected)
    if mode != "out-of-range":
        monkeypatch.setattr(segmentation, "detrend_window_signal", _unexpected)

    def legacy_beam(steering_vectors, signal_matrix):
        _assert_exact(steering_vectors, steering)
        _assert_exact(signal_matrix, reference)
        return np.broadcast_to(
            np.arange(N_THETAS, dtype=np.float32)[:, None], (N_THETAS, N_SAMPLES)
        )

    beam = Mock(side_effect=legacy_beam)
    monkeypatch.setattr(segmentation, "beamformer_given_steering_nomean_fast", beam)
    output = _session(signal, steering, skip_detrend=skip_detrend)
    assert beam.call_count == 1
    assert legacy_detrend.call_count == int(mode == "ineligible")
    assert guarded_fallback.call_count == int(mode == "out-of-range")
    expected_beam = np.broadcast_to(
        np.arange(N_THETAS, dtype=np.float16), (1, N_WINDOWS, N_THETAS)
    )
    _assert_exact(output["windowed_beamformer"], expected_beam)
