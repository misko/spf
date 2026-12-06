import numpy as np
from numba import config, get_num_threads, njit, prange, threading_layer

from spf.rf import get_phase_diff, get_stats_for_signal_window

WINDOW_SIZE = 2048
NUMPY_PAIRWISE_BLOCK_SIZE = 128
# Two complex products contribute up to four terms per beam component.
MAX_SIGNAL_COMPONENT = np.sqrt(np.finfo(np.float32).max) / 4.0

# NumPy's summation order is an implementation detail. Use the fused reduction
# only with versions checked against the existing beamformer and np.mean.
SUPPORTED_NUMPY_VERSIONS = ("2.1.3", "2.4.6")


def _is_contiguous_complex64(array, shape):
    return (
        type(array) is np.ndarray
        and array.shape == shape
        and array.dtype == np.complex64
        and array.flags.c_contiguous
        and array.flags.aligned
    )


def _is_window_signal(signal):
    return _is_contiguous_complex64(signal, (2, 524288))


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


@njit(parallel=True, nogil=True)
def _windowed_beamformer(steering, signal):
    n_windows = signal.shape[1] // WINDOW_SIZE
    n_blocks = WINDOW_SIZE // NUMPY_PAIRWISE_BLOCK_SIZE
    means = np.empty((steering.shape[0], n_windows), dtype=np.float32)
    for window in prange(n_windows):
        magnitude = np.empty(WINDOW_SIZE, dtype=np.float32)
        blocks = np.empty(n_blocks, dtype=np.float32)
        start = window * WINDOW_SIZE
        for theta in range(steering.shape[0]):
            s0, s1 = steering[theta, 0], steering[theta, 1]
            for sample in range(WINDOW_SIZE):
                x0 = signal[0, start + sample]
                x1 = signal[1, start + sample]
                # Match the fast beamformer's float32 products and float64 sums.
                real = 0.0 + (s0.real * x0.real - s0.imag * x0.imag)
                real += s1.real * x1.real - s1.imag * x1.imag
                imag = 0.0 + (s0.real * x0.imag + s0.imag * x0.real)
                imag += s1.real * x1.imag + s1.imag * x1.real
                magnitude[sample] = (real**2 + imag**2) ** 0.5

            for block in range(n_blocks):
                blocks[block] = _sum_numpy_pairwise_block(
                    magnitude, block * NUMPY_PAIRWISE_BLOCK_SIZE
                )

            # NumPy recursively bisects a contiguous window into 128-value blocks.
            remaining = n_blocks
            while remaining > 1:
                remaining //= 2
                for block in range(remaining):
                    blocks[block] = blocks[2 * block] + blocks[2 * block + 1]
            means[theta, window] = blocks[0] / np.float32(WINDOW_SIZE)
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
