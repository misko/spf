import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from spf.rf import get_avg_phase_fast2


SAMPLES = 64
EVENT_TIMEOUT = 10


def iq_frame(radio, frame):
    carrier = np.arange(SAMPLES) * 0.13
    phase = 0.1 + 0.32 * frame + 0.14 * radio
    tones = np.exp(1j * np.stack((carrier + phase, carrier)))
    return ((114 + 7 * radio + frame) * tones).astype(np.complex64)


def test_phase_nogil_matches_original_bytes_even_concurrently():
    zeros = np.zeros((2, SAMPLES), dtype=np.complex64)
    tones = iq_frame(1, 3)
    rng = np.random.default_rng(42)
    noise = (
        rng.normal(size=(2, 16384)) + 1j * rng.normal(size=(2, 16384))
    ).astype(np.complex64)
    wrap = np.array([np.pi - 1e-6, -np.pi + 1e-6, np.pi, -np.pi])
    edges = np.vstack(
        (np.exp(1j * np.tile(wrap, 4096)), np.ones(16384))
    ).astype(np.complex64)
    cases = [zeros, tones, noise, edges]
    original = njit(nogil=False)(get_avg_phase_fast2.py_func)
    expected = [original(iq).tobytes() for iq in cases]
    assert get_avg_phase_fast2.targetoptions.get("nogil") is True
    for iq, expected_bytes in zip(cases, expected, strict=True):
        result = get_avg_phase_fast2(iq)
        assert result.shape == (2,) and result.dtype == np.float32
        assert result.tobytes() == expected_bytes

    start = threading.Barrier(2, timeout=EVENT_TIMEOUT)

    def evaluate(in_order):
        for index in in_order:
            start.wait()
            assert get_avg_phase_fast2(cases[index]).tobytes() == expected[index]

    with ThreadPoolExecutor(max_workers=2) as executor:
        forward = executor.submit(evaluate, range(len(cases)))
        reverse = executor.submit(evaluate, reversed(range(len(cases))))
        forward.result()
        reverse.result()
