import ctypes
from types import SimpleNamespace

import numpy as np
import pytest


class Buffer:
    def __init__(self, samples, device):
        self.samples = samples
        self.device = device
        self._buffer = samples.ctypes.data
        self.step = samples.strides[0]

    def __len__(self):
        return self.samples.nbytes


@pytest.fixture
def receive_buffer(monkeypatch):
    try:
        import iio
    except (ImportError, OSError) as error:
        pytest.skip(f"pylibiio v0 is unavailable: {error}")
    from spf.pi_inference import iio_decoder

    samples = np.array(
        [[-2048, 2047, 0, -1], [0, -5, -2, 0], [1, 0, 7, -13]], dtype=np.int16
    )
    device = SimpleNamespace(_device=ctypes.c_void_p(1))
    buffer = Buffer(samples, device)
    data_format = SimpleNamespace(
        bits=12,
        length=16,
        shift=0,
        repeat=1,
        is_signed=True,
        is_fully_defined=True,
        is_be=False,
        with_scale=False,
    )
    channels = tuple(
        SimpleNamespace(
            id=f"voltage{index}",
            index=index,
            device=device,
            scan_element=True,
            enabled=True,
            output=False,
            data_format=data_format,
            _channel=index,
        )
        for index in range(4)
    )
    monkeypatch.setattr(iio, "_buffer_start", lambda native: native)
    monkeypatch.setattr(iio, "_buffer_end", lambda native: native + samples.nbytes)
    monkeypatch.setattr(iio_decoder, "_buffer_first", lambda native, lane: native + lane * 2)
    return iio_decoder, buffer, channels


def test_decoder_matches_pyadi_and_owns_samples_across_refills(receive_buffer):
    iio_decoder, buffer, channels = receive_buffer
    samples = buffer.samples
    expected = np.stack(
        (samples[:, 0] + 1j * samples[:, 1], samples[:, 2] + 1j * samples[:, 3])
    )
    expected = expected.astype(np.complex64)
    iio_decoder.warm_decoder()
    decoder = iio_decoder.prepare_decoder(buffer, channels, len(samples))

    iq = decoder.decode(buffer, len(buffer))

    assert iq.dtype == np.complex64
    assert iq.flags.c_contiguous and iq.flags.owndata
    np.testing.assert_array_equal(iq.view(np.uint32), expected.view(np.uint32))
    samples.fill(0)
    np.testing.assert_array_equal(decoder.decode(buffer, len(buffer)), np.zeros_like(iq))
    np.testing.assert_array_equal(iq.view(np.uint32), expected.view(np.uint32))


def test_decoder_rejects_short_refill_and_invalidated_buffer(receive_buffer, monkeypatch):
    iio_decoder, buffer, channels = receive_buffer
    decoder = iio_decoder.prepare_decoder(buffer, channels, len(buffer.samples))

    with pytest.raises(RuntimeError, match="IIO refill returned"):
        decoder.decode(buffer, len(buffer) - 8)

    monkeypatch.setattr(iio_decoder, "_buffer_first", lambda native, lane: native)
    with pytest.raises(RuntimeError, match="layout changed during refill"):
        decoder.decode(buffer, len(buffer))

    buffer._buffer = None
    with pytest.raises(RuntimeError, match="IIO buffer is closed"):
        decoder.decode(buffer, len(buffer))
