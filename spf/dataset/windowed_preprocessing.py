import numpy as np
from numba import config, get_num_threads, njit, prange, threading_layer

from spf.rf import get_phase_diff, get_stats_for_signal_window
from spf.sdrpluto.detrend import detrend_np

WINDOW_SIZE = 2048
NUMPY_PAIRWISE_BLOCK_SIZE = 128
_BEAM_BLOCKS = WINDOW_SIZE // NUMPY_PAIRWISE_BLOCK_SIZE
_WINDOW_SIGNAL_SHAPE = (2, 524288)
_DETREND_WINDOW_SIZE = 1024
_DETREND_WINDOWS = _WINDOW_SIGNAL_SHAPE[1] // _DETREND_WINDOW_SIZE
_DETREND_BLOCKS = _DETREND_WINDOW_SIZE // NUMPY_PAIRWISE_BLOCK_SIZE
_MAX_DETREND_COMPONENT = 2.0**100
# Two complex products contribute up to four terms per beam component.
MAX_SIGNAL_COMPONENT = np.sqrt(np.finfo(np.float32).max) / 4.0

# NumPy's summation order is an implementation detail. These versions were
# checked against the existing beamformer and detrend reductions.
SUPPORTED_NUMPY_VERSIONS = ("2.1.3", "2.4.6")

_DETREND_TIME = np.linspace(0, 1, _DETREND_WINDOW_SIZE, dtype=np.float32)
_DETREND_TIME_MEAN = np.mean(_DETREND_TIME)
_DETREND_CENTERED_TIME = _DETREND_TIME - _DETREND_TIME_MEAN
_DETREND_DENOMINATOR = np.sum(_DETREND_CENTERED_TIME**2)
_DETREND_TIME.setflags(write=False)
_DETREND_CENTERED_TIME.setflags(write=False)


def _is_contiguous_complex64(array, shape):
    return (
        type(array) is np.ndarray
        and array.shape == shape
        and array.dtype == np.complex64
        and array.flags.c_contiguous
        and array.flags.aligned
    )


def _is_window_signal(signal):
    return _is_contiguous_complex64(signal, _WINDOW_SIGNAL_SHAPE)


def _max_component_magnitude(array):
    components = array.view(np.float32)
    return np.maximum(-components.min(), components.max())


def supports_detrended_window_signal(signal):
    eligible = (
        _is_window_signal(signal)
        and _max_component_magnitude(signal) <= MAX_SIGNAL_COMPONENT
    )
    if not eligible:
        return False

    # Selecting the backend is lazy. Workqueue cannot run kernels concurrently
    # when the two radio workers release the GIL.
    get_num_threads()
    return threading_layer() in ("omp", "tbb")


def supports_fused_windowed_preprocessing(signal, steering, window_size, stride, trim):
    return (
        not config.DISABLE_JIT
        and np.__version__ in SUPPORTED_NUMPY_VERSIONS
        and type(window_size) is int
        and window_size == WINDOW_SIZE
        and type(stride) is int
        and stride == WINDOW_SIZE
        and type(trim) is float
        and trim == 20.0
        and _is_window_signal(signal)
        and _is_contiguous_complex64(steering, (65, 2))
        and _max_component_magnitude(steering) <= 1.0
        # Numba does not report the underflow status of the mean to NumPy.
        and np.geterr()["under"] == "ignore"
    )


def unique_steering(steering):
    row_dtype = np.dtype((np.void, steering.shape[1] * steering.itemsize))
    row_bytes = steering.view(row_dtype).ravel()
    _, first, inverse = np.unique(row_bytes, return_index=True, return_inverse=True)
    return steering[first], inverse


@njit(inline="always")
def _sum_numpy_pairwise_block(values, start):
    # Eight independent accumulators preserve NumPy's float32 addition order.
    r0 = values[start]
    r1 = values[start + 1]
    r2 = values[start + 2]
    r3 = values[start + 3]
    r4 = values[start + 4]
    r5 = values[start + 5]
    r6 = values[start + 6]
    r7 = values[start + 7]
    for i in range(start + 8, start + NUMPY_PAIRWISE_BLOCK_SIZE, 8):
        r0 += values[i]
        r1 += values[i + 1]
        r2 += values[i + 2]
        r3 += values[i + 3]
        r4 += values[i + 4]
        r5 += values[i + 5]
        r6 += values[i + 6]
        r7 += values[i + 7]
    return ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))


@njit(inline="always")
def _sum_detrend_window(values, totals):
    for block in range(_DETREND_BLOCKS):
        totals[block] = _sum_numpy_pairwise_block(
            values, block * NUMPY_PAIRWISE_BLOCK_SIZE
        )
    lo = (totals[0] + totals[1]) + (totals[2] + totals[3])
    hi = (totals[4] + totals[5]) + (totals[6] + totals[7])
    # NumPy's outer accumulator starts at positive zero.
    return np.float32(0.0) + (lo + hi)


@njit(inline="always")
def _fit_detrend_component(values, centered_time, products, totals, time_mean, denominator):
    mean = _sum_detrend_window(values, totals) / np.float32(_DETREND_WINDOW_SIZE)
    for sample in range(_DETREND_WINDOW_SIZE):
        products[sample] = (values[sample] - mean) * centered_time[sample]
    slope = _sum_detrend_window(products, totals) / denominator
    intercept = mean - slope * time_mean
    return slope, intercept


@njit(nogil=True, fastmath=False)
def _detrend_numba_workspace(signal, time, centered_time, time_mean, denominator):
    output = np.empty_like(signal)
    products = np.empty(_DETREND_WINDOW_SIZE, dtype=np.float32)
    totals = np.empty(_DETREND_BLOCKS, dtype=np.float32)
    zero = np.float32(0.0)

    for antenna in range(signal.shape[0]):
        for window in range(signal.shape[1]):
            values = signal[antenna, window]
            real_slope, real_intercept = _fit_detrend_component(
                values[:, 0], centered_time, products, totals, time_mean, denominator
            )
            imag_slope, imag_intercept = _fit_detrend_component(
                values[:, 1], centered_time, products, totals, time_mean, denominator
            )
            for sample in range(_DETREND_WINDOW_SIZE):
                real = values[sample, 0] - (real_slope * time[sample] + real_intercept)
                imag = values[sample, 1] - (imag_slope * time[sample] + imag_intercept)
                # Match the signs of zero in NumPy's real + 1j * imag.
                output[antenna, window, sample, 0] = real + zero * imag
                output[antenna, window, sample, 1] = zero + imag

    return output


def _supports_window_detrend(signal):
    if (
        config.DISABLE_JIT
        or np.__version__ not in SUPPORTED_NUMPY_VERSIONS
        or not _is_window_signal(signal)
        or np.geterr()["under"] != "ignore"
    ):
        return False

    # This bound leaves headroom for the float32 window reductions. Let NumPy
    # report any floating-point diagnostics for inputs rejected by the scan.
    components = signal.view(np.float32)
    with np.errstate(invalid="ignore"):
        low, high = components.min(), components.max()
    return low >= -_MAX_DETREND_COMPONENT and high <= _MAX_DETREND_COMPONENT


def detrend_window_signal(signal):
    if not _supports_window_detrend(signal):
        return detrend_np(signal)

    components = signal.view(np.float32).reshape(
        _WINDOW_SIGNAL_SHAPE[0], _DETREND_WINDOWS, _DETREND_WINDOW_SIZE, 2
    )
    output = _detrend_numba_workspace(
        components,
        _DETREND_TIME,
        _DETREND_CENTERED_TIME,
        _DETREND_TIME_MEAN,
        _DETREND_DENOMINATOR,
    )
    return output.view(np.complex64).reshape(_WINDOW_SIGNAL_SHAPE)


@njit(inline="always")
def _beam_sample_magnitude(s0, s1, x0_real, x0_imag, x1_real, x1_imag):
    # Match the fast beamformer's float32 products and float64 sums.
    real = 0.0 + (s0.real * x0_real - s0.imag * x0_imag)
    real += s1.real * x1_real - s1.imag * x1_imag
    imag = 0.0 + (s0.real * x0_imag + s0.imag * x0_real)
    imag += s1.real * x1_imag + s1.imag * x1_real
    return np.float32((real**2 + imag**2) ** 0.5)


@njit(inline="always")
def _mean_beam_blocks(blocks):
    # NumPy recursively bisects a contiguous window into 128-value blocks.
    remaining = _BEAM_BLOCKS
    while remaining > 1:
        remaining //= 2
        for block in range(remaining):
            blocks[block] = blocks[2 * block] + blocks[2 * block + 1]
    return blocks[0] / np.float32(WINDOW_SIZE)


@njit(parallel=True, nogil=True)
def _windowed_beamformer(steering, signal):
    n_windows = signal.shape[1] // WINDOW_SIZE
    n_thetas = steering.shape[0]
    means = np.empty((n_thetas, n_windows), dtype=np.float32)
    for window in prange(n_windows):
        components = np.empty((4, NUMPY_PAIRWISE_BLOCK_SIZE), dtype=np.float32)
        magnitude = np.empty(NUMPY_PAIRWISE_BLOCK_SIZE, dtype=np.float32)
        blocks = np.empty((n_thetas, _BEAM_BLOCKS), dtype=np.float32)
        for block in range(_BEAM_BLOCKS):
            start = window * WINDOW_SIZE + block * NUMPY_PAIRWISE_BLOCK_SIZE
            for sample in range(NUMPY_PAIRWISE_BLOCK_SIZE):
                x0, x1 = signal[0, start + sample], signal[1, start + sample]
                components[0, sample], components[1, sample] = x0.real, x0.imag
                components[2, sample], components[3, sample] = x1.real, x1.imag
            for theta in range(n_thetas):
                s0, s1 = steering[theta, 0], steering[theta, 1]
                for sample in range(NUMPY_PAIRWISE_BLOCK_SIZE):
                    magnitude[sample] = _beam_sample_magnitude(
                        s0,
                        s1,
                        components[0, sample],
                        components[1, sample],
                        components[2, sample],
                        components[3, sample],
                    )
                blocks[theta, block] = _sum_numpy_pairwise_block(magnitude, 0)
        for theta in range(n_thetas):
            means[theta, window] = _mean_beam_blocks(blocks[theta])
    return means


@njit(parallel=True, nogil=True)
def _window_stats(signal, trim):
    n_windows = signal.shape[1] // WINDOW_SIZE
    stats = np.empty((n_windows, 3), dtype=np.float32)
    for window in prange(n_windows):
        start = window * WINDOW_SIZE
        samples = signal[:, start : start + WINDOW_SIZE]
        phase = get_phase_diff(samples).astype(np.float32)
        stats[window] = get_stats_for_signal_window(samples, phase, 0, WINDOW_SIZE, trim)
    return stats


def windowed_beamformer_and_stats(signal, steering, trim):
    unique_rows, theta_rows = unique_steering(steering)
    beamformer = _windowed_beamformer(unique_rows, signal)[theta_rows].T
    return beamformer, _window_stats(signal, trim)
