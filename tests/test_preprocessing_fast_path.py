from types import SimpleNamespace

import numba
import numpy as np
import pytest

from spf.dataset import segmentation, windowed_preprocessing
from spf.rf import precompute_steering_vectors


WINDOW_SIZE = 2048
N_WINDOWS = 256
N_SAMPLES = WINDOW_SIZE * N_WINDOWS
N_THETAS = 65
SUPPORTED_NUMPY = pytest.mark.skipif(
    np.__version__ not in {"2.1.3", "2.4.6"},
    reason="these NumPy releases have qualified float32 reductions",
)


@pytest.fixture(scope="module")
def supported_session():
    rng = np.random.default_rng(42)
    signal = rng.standard_normal((2, N_SAMPLES, 2), dtype=np.float32)
    signal = signal.view(np.complex64).reshape(2, N_SAMPLES)
    windows = signal.reshape(2, N_WINDOWS, WINDOW_SIZE)
    windows[:, 0] = 0
    windows[0, 1] = 1 + 1j
    windows[1, 1] = -1 - 1j
    windows[0, 2, ::3] = complex(-0.0, -0.0)
    tone = np.exp(2j * np.pi * 13 * np.arange(WINDOW_SIZE) / WINDOW_SIZE)
    windows[0, 33:48] += 100 * tone
    windows[1, 33:48] += 80 * np.exp(3.13j) * tone
    # Place float32 rounding ties at the edges of NumPy's pairwise sum blocks.
    windows[0, -1] = 1
    windows[0, -1, [0, 7, 8, 127, 128, 1023, 1024, 2047]] = 2**22
    windows[1, -1] = 0

    steering = np.ascontiguousarray(
        precompute_steering_vectors(
            receiver_positions=np.array([[0, 0], [0.063, 0]], dtype=np.float32),
            carrier_frequency=2.4e9,
            spacing=N_THETAS,
            offset=0.37,
        ),
        dtype=np.complex64,
    )
    steering[1] = 1
    steering[5] = steering[1]
    steering[5, 1] = np.nextafter(np.float32(1), np.float32(0))
    steering[28] = steering[1]
    steering[63] = steering[5]
    return signal, steering


@pytest.fixture
def one_numba_thread():
    original = numba.get_num_threads()
    numba.set_num_threads(1)
    try:
        yield
    finally:
        numba.set_num_threads(original)


@pytest.fixture
def fused_backend(one_numba_thread):
    if numba.config.DISABLE_JIT or numba.threading_layer() == "workqueue":
        pytest.skip("fused preprocessing requires a thread-safe Numba compiler backend")


def _segment(signal, steering, **overrides):
    return segmentation.segment_session(
        signal,
        **{
            **segmentation.DEFAULT_SEGMENT_ARGS,
            "steering_vectors": steering,
            "gpu": False,
            "skip_segmentation": True,
            "skip_detrend": False,
            "fast_beamformer": True,
            **overrides,
        },
    )


def _assert_same_array(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)
    assert actual.tobytes() == expected.tobytes()


@SUPPORTED_NUMPY
@pytest.mark.parametrize(
    "identity_detrend", [False, True], ids=["live", "edge-windows"]
)
def test_fused_segment_session_matches_legacy(
    supported_session, fused_backend, monkeypatch, identity_detrend
):
    signal, steering = supported_session
    if identity_detrend:
        monkeypatch.setattr(segmentation, "detrend_np", lambda v: v)
        monkeypatch.setattr(segmentation, "detrend_window_signal", lambda v: v)

    legacy_beam = segmentation.beamformer_given_steering_nomean_fast
    legacy_stats = segmentation.get_all_windows_stats
    legacy_unrounded = {}

    def capture_beam(**kwargs):
        samples = legacy_beam(**kwargs)
        legacy_unrounded["windowed_beamformer"] = (
            samples.reshape(N_THETAS, N_WINDOWS, WINDOW_SIZE).mean(axis=2).T
        )
        return samples

    def capture_stats(**kwargs):
        indices, stats = legacy_stats(**kwargs)
        legacy_unrounded["all_windows_stats"] = stats
        return indices, stats

    with monkeypatch.context() as baseline:
        baseline.setattr(
            segmentation,
            "supports_fused_windowed_preprocessing",
            lambda *args, **kwargs: False,
        )
        baseline.setattr(
            segmentation, "beamformer_given_steering_nomean_fast", capture_beam
        )
        baseline.setattr(segmentation, "get_all_windows_stats", capture_stats)
        expected = _segment(signal, steering)

    fused = segmentation.windowed_beamformer_and_stats
    fused_unrounded = []

    def capture_fused(*args, **kwargs):
        result = fused(*args, **kwargs)
        fused_unrounded.append(result)
        return result

    monkeypatch.setattr(segmentation, "windowed_beamformer_and_stats", capture_fused)
    actual = _segment(signal, steering)
    assert actual.keys() == expected.keys() == {
        "windowed_beamformer",
        "all_windows_stats",
    }
    assert actual["windowed_beamformer"].shape == (1, N_WINDOWS, N_THETAS)
    assert actual["all_windows_stats"].shape == (1, 3, N_WINDOWS)
    for key in expected:
        assert actual[key].dtype == np.float16
        _assert_same_array(actual[key], expected[key])

    assert len(fused_unrounded) == 1
    beam, stats = fused_unrounded[0]
    assert beam.dtype == stats.dtype == np.float32
    _assert_same_array(beam, legacy_unrounded["windowed_beamformer"])
    _assert_same_array(stats, legacy_unrounded["all_windows_stats"])
    if identity_detrend:
        assert beam[1, 1] == beam[1, 28] == 0
        assert beam[1, 5] == beam[1, 63] > 0
        if numba.config.NUMBA_NUM_THREADS >= 4:
            numba.set_num_threads(4)
            threaded = _segment(signal, steering)
            assert len(fused_unrounded) == 2
            for key in expected:
                _assert_same_array(threaded[key], expected[key])
            _assert_same_array(fused_unrounded[1][0], beam)
            _assert_same_array(fused_unrounded[1][1], stats)


def test_steering_deduplicates_only_byte_identical_rows():
    steering = np.ones((5, 2), dtype=np.complex64)
    steering[1, 1] = np.nextafter(np.float32(1), np.float32(0))
    steering[2, 0] = complex(1.0, -0.0)
    steering[4] = steering[2]

    unique, inverse = windowed_preprocessing.unique_steering(steering)

    assert len(unique) == 3
    _assert_same_array(unique[inverse], steering)


def _with_value(values, value):
    result = values.copy()
    result[0, -1] = value
    return result


@SUPPORTED_NUMPY
@pytest.mark.parametrize(
    ("field", "replace"),
    [
        pytest.param("signal", lambda a: a.astype(np.complex128), id="iq-complex128"),
        pytest.param("signal", lambda a: a[:, ::-1], id="iq-strided"),
        pytest.param("signal", lambda a: a[:, :-2048], id="iq-short"),
        pytest.param(
            "steering", lambda a: a.astype(np.complex128), id="steering-complex128"
        ),
        pytest.param("steering", np.asfortranarray, id="steering-fortran"),
        pytest.param("steering", lambda a: a[:-1], id="steering-64-bins"),
        pytest.param(
            "steering", lambda a: _with_value(a, np.inf), id="steering-inf"
        ),
        pytest.param(
            "steering", lambda a: _with_value(a, 2), id="steering-outside-unit-range"
        ),
        pytest.param("window_size", lambda n: n // 2, id="window-size"),
        pytest.param("window_size", float, id="window-float"),
        pytest.param("stride", lambda n: n // 2, id="stride"),
        pytest.param("trim", lambda n: n + 10.0, id="trim"),
    ],
)
def test_fusion_guard_rejects_unsupported_inputs(supported_session, field, replace):
    signal, steering = supported_session
    args = {
        "signal": signal,
        "steering": steering,
        "window_size": WINDOW_SIZE,
        "stride": WINDOW_SIZE,
        "trim": 20.0,
    }
    args[field] = replace(args[field])
    assert not segmentation.supports_fused_windowed_preprocessing(**args)


@pytest.mark.parametrize(
    "mode",
    [
        "cpu",
        "gpu",
        "skip_beamformer",
        "segment",
        "skip_detrend",
        "nonfinite_iq",
        "steering_complex128",
        pytest.param("workqueue", marks=SUPPORTED_NUMPY),
    ],
)
def test_segment_session_retains_other_modes(
    supported_session, one_numba_thread, monkeypatch, mode
):
    signal, steering = supported_session
    if mode == "nonfinite_iq":
        signal = _with_value(signal, np.nan)
    if mode == "steering_complex128":
        steering = steering.astype(np.complex128)
    if mode == "workqueue":
        initialized = False

        def initialize_backend():
            nonlocal initialized
            initialized = True
            return 1

        def selected_backend():
            assert initialized
            return "workqueue"

        monkeypatch.setattr(
            windowed_preprocessing, "get_num_threads", initialize_backend
        )
        monkeypatch.setattr(windowed_preprocessing, "threading_layer", selected_backend)
    bin_values = np.arange(N_THETAS, dtype=np.float32)

    def beamformer(signal_matrix, steering_vectors):
        assert signal_matrix.shape == signal.shape
        np.testing.assert_array_equal(steering_vectors, steering)
        return np.broadcast_to(bin_values[:, None], (N_THETAS, N_SAMPLES))

    def unexpected_fusion(*args, **kwargs):
        pytest.fail(f"{mode} should use the existing preprocessing path")

    monkeypatch.setattr(segmentation, "detrend_np", lambda v: v)
    monkeypatch.setattr(
        segmentation, "windowed_beamformer_and_stats", unexpected_fusion
    )
    legacy_beamformer = {
        "cpu": "beamformer_given_steering_nomean",
        "gpu": "beamformer_given_steering_nomean_cp",
    }.get(mode, "beamformer_given_steering_nomean_fast")
    monkeypatch.setattr(segmentation, legacy_beamformer, beamformer)
    monkeypatch.setattr(
        segmentation,
        "cp",
        SimpleNamespace(asarray=np.asarray, asnumpy=np.asarray),
        raising=False,
    )
    results = _segment(
        signal,
        steering,
        gpu=mode == "gpu",
        skip_beamformer=mode == "skip_beamformer",
        skip_detrend=mode == "skip_detrend",
        skip_segmentation=mode != "segment",
        fast_beamformer=mode != "cpu",
    )

    if mode == "skip_beamformer":
        expected_beam = np.full((1, N_WINDOWS, N_THETAS), np.nan, dtype=np.float16)
    else:
        expected_beam = np.broadcast_to(bin_values, (1, N_WINDOWS, N_THETAS)).astype(
            np.float16
        )
    _assert_same_array(results["windowed_beamformer"], expected_beam)
    assert results["all_windows_stats"].shape == (1, 3, N_WINDOWS)
    assert results["all_windows_stats"].dtype == np.float16
    if mode == "segment":
        expected_mask = np.zeros((1, N_WINDOWS), dtype=bool)
        expected_mask[0, 33:48] = True
        _assert_same_array(results["downsampled_segmentation_mask"], expected_mask)
        spans = [(s["start_idx"], s["end_idx"]) for s in results["simple_segmentation"]]
        assert spans == [(33 * WINDOW_SIZE, 48 * WINDOW_SIZE)]
    else:
        assert results.keys() == {"windowed_beamformer", "all_windows_stats"}


@SUPPORTED_NUMPY
def test_fused_kernel_error_reaches_caller(
    supported_session, fused_backend, monkeypatch
):
    def raise_kernel_error(*args, **kwargs):
        raise RuntimeError("fused kernel failed")

    monkeypatch.setattr(segmentation, "detrend_np", lambda v: v)
    monkeypatch.setattr(
        segmentation, "windowed_beamformer_and_stats", raise_kernel_error
    )
    with pytest.raises(RuntimeError, match="fused kernel failed"):
        _segment(*supported_session)


@SUPPORTED_NUMPY
@pytest.mark.parametrize(
    ("setting", "error"), [("over", "overflow"), ("under", "underflow")]
)
def test_segment_session_preserves_numpy_floating_point_errors(
    supported_session, fused_backend, monkeypatch, setting, error
):
    signal, steering = supported_session
    signal = signal.copy()
    if error == "overflow":
        signal[0, :WINDOW_SIZE] = np.complex64(2e37)
    else:
        signal[0, 0] = np.finfo(np.float32).smallest_subnormal

    def unexpected_fusion(*args, **kwargs):
        pytest.fail(f"{error} should be reported by the NumPy reduction")

    monkeypatch.setattr(segmentation, "detrend_np", lambda v: v)
    monkeypatch.setattr(
        segmentation, "windowed_beamformer_and_stats", unexpected_fusion
    )
    with (
        np.errstate(**{setting: "raise"}),
        pytest.raises(FloatingPointError, match=error),
    ):
        _segment(signal, steering)
