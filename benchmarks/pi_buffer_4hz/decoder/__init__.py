"""Single-pass decoder for the paired Pluto's ordinary libiio v0 RX buffer."""

import ctypes
import sys
import weakref

import iio
import numpy as np
from numba import njit


_WORDS_PER_SCAN = 4
_WORD_BYTES = ctypes.sizeof(ctypes.c_int16)
_SCAN_BYTES = _WORDS_PER_SCAN * _WORD_BYTES
_CHANNEL_IDS = ("voltage0", "voltage1", "voltage2", "voltage3")
_FIRST_SAMPLE = iio._lib.iio_buffer_first
_FIRST_SAMPLE.argtypes = (iio._BufferPtr, iio._ChannelPtr)
_FIRST_SAMPLE.restype = ctypes.c_void_p


@njit(nogil=True)
def _decode_words(words, output):
    # Converting signed integers directly preserves the positive zero in both
    # components of PyADI's I + 1j*Q, including when Q is negative.
    for sample in range(words.shape[0]):
        output[0, sample, 0] = words[sample, 0]
        output[0, sample, 1] = words[sample, 1]
        output[1, sample, 0] = words[sample, 2]
        output[1, sample, 1] = words[sample, 3]


def warm_standard_iio_decoder():
    """Compile the conversion kernel before timing or concurrent RX."""
    words = np.zeros((1, _WORDS_PER_SCAN), dtype=np.int16)
    output = np.empty((2, 1, 2), dtype=np.float32)
    _decode_words(words, output)


class _StandardIioDecoder:
    def __init__(self, rx_buffer, channels, sample_count):
        self._buffer = weakref.ref(rx_buffer)
        self._channels = channels
        self._sample_count = sample_count
        self._nbytes = sample_count * _SCAN_BYTES
        self._word_array = ctypes.c_int16 * (sample_count * _WORDS_PER_SCAN)

    def decode(self, rx_buffer, refill_nbytes):
        """Return owned (2, N) complex64 IQ; finish before the next refill or close."""
        if self._buffer() is not rx_buffer:
            raise RuntimeError("Decoder was prepared for a different IIO buffer")
        if refill_nbytes != self._nbytes:
            raise RuntimeError(
                f"IIO refill returned {refill_nbytes} bytes, expected {self._nbytes}"
            )

        native = rx_buffer._buffer
        start = iio._buffer_start(native)
        end = iio._buffer_end(native)
        if not start or not end or start % _WORD_BYTES or end - start != self._nbytes:
            raise RuntimeError("IIO buffer has an invalid data span")

        # Refill can update the server's scan mask and native sample stride.
        if rx_buffer.step != _SCAN_BYTES or any(
            _FIRST_SAMPLE(native, channel._channel) != start + index * _WORD_BYTES
            for index, channel in enumerate(self._channels)
        ):
            raise RuntimeError("IIO buffer layout changed during refill")

        words = np.ctypeslib.as_array(self._word_array.from_address(start)).reshape(
            self._sample_count, _WORDS_PER_SCAN
        )
        iq = np.empty((2, self._sample_count), dtype=np.complex64)
        _decode_words(words, iq.view(np.float32).reshape(2, self._sample_count, 2))
        return iq


def prepare_standard_iio_decoder(rx_buffer, rx_channels, sample_count):
    """Validate the dual-IQ le:S12/16>>0 scan layout on a newly refilled buffer."""
    if sys.byteorder != "little":
        raise RuntimeError("Standard IIO decoder requires a little-endian host")
    if sample_count <= 0 or len(rx_buffer) != sample_count * _SCAN_BYTES:
        raise RuntimeError("Unexpected IIO buffer size for four signed 16-bit lanes")

    channels = tuple(rx_channels)
    if tuple(channel.id for channel in channels) != _CHANNEL_IDS:
        raise RuntimeError("Expected the four IIO scan channels in I0,Q0,I1,Q1 order")
    device_address = ctypes.cast(rx_buffer.device._device, ctypes.c_void_p).value
    for index, channel in enumerate(channels):
        if ctypes.cast(channel.device._device, ctypes.c_void_p).value != device_address:
            raise RuntimeError(f"IIO scan channel {channel.id} belongs to another device")
        if not channel.scan_element or not channel.enabled or channel.output or channel.index != index:
            raise RuntimeError(f"Unexpected IIO scan index or enable state for {channel.id}")
        fmt = channel.data_format
        if (
            (fmt.bits, fmt.length, fmt.shift, fmt.repeat) != (12, 16, 0, 1)
            or not fmt.is_signed
            or not fmt.is_fully_defined
            or fmt.is_be
            or fmt.with_scale
        ):
            raise RuntimeError(f"Expected the le:S12/16>>0 format for {channel.id}")

    return _StandardIioDecoder(rx_buffer, channels, sample_count)
