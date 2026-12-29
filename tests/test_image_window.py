"""Check packed patch extraction directly against padded images."""

from types import SimpleNamespace

import numpy as np
import pytest

from sparsedrive import image_window
from sparsedrive.image_residual import native, unpack


@pytest.fixture
def words():
    # With offset zero the one-element tuple stands in for a byte pointer.
    return SimpleNamespace(
        address_of=lambda x: x,
        make_tensor_from_addr=lambda x, shape, dtype, storage_scope: x.view(dtype).reshape(shape),
        Parallel=range,
        serial=lambda n, annotations=None: range(n),
        if_then_else=lambda cond, x, y: x if cond else y,
        Cast=lambda dtype, x: np.dtype(dtype).type(x),
    )


@pytest.mark.parametrize("stride", [1, 2])
@pytest.mark.parametrize("width", [22, 44, 64, 88, 176])
def test_windows(monkeypatch, words, stride, width):
    monkeypatch.setattr(image_window, "T", words)
    height, channels, pad = 16, 64, 131
    pitch = (width + 3) // 4 * 4
    x = np.random.default_rng(12).integers(256, size=(1, height * stride, width * stride, channels), dtype=np.uint8)
    src = native(x)
    tiles = height * pitch // 64
    windows = np.empty((tiles, 9 * channels * 64), dtype=np.uint8)
    shortcut = np.empty((tiles, channels * 64), dtype=np.uint8)
    for t in range(tiles):
        image_window.neighbors.orig_func((windows[t],), (src,), 0, t, stride, height, width, channels, pad)
        if stride == 2:
            image_window.downsample.orig_func((shortcut[t],), (src,), 0, t, height, width, channels)

    padded = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=pad)
    patches = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
    ref = patches[:, ::stride, ::stride].transpose(0, 1, 2, 4, 5, 3).reshape(1, height, width, 9 * channels)
    np.testing.assert_array_equal(unpack(windows, height, width, 9 * channels), ref)
    if stride == 2:
        np.testing.assert_array_equal(unpack(shortcut, height, width, channels), x[:, ::2, ::2])


@pytest.mark.parametrize("height,width", [(64, 176), (32, 88), (16, 44)])
def test_upsample(monkeypatch, words, height, width):
    from sparsedrive import image_pyramid

    monkeypatch.setattr(image_pyramid, "T", words)
    channels = 256
    x = np.random.default_rng(39).integers(256, size=(1, height // 2, width // 2, channels), dtype=np.uint8)
    src = native(x)
    tiles = height * width // 64
    dst = np.empty((tiles, 64 * channels), dtype=np.uint8)
    for t in range(tiles):
        image_pyramid.upsample.orig_func({t * 64 * channels: dst[t]}, (src,), t, height, width)
    np.testing.assert_array_equal(unpack(dst, height, width, channels), np.repeat(np.repeat(x, 2, axis=1), 2, axis=2))


def test_smoothing_strips(monkeypatch, words):
    """A 64-site product spans four disjoint rows of a 16-column strip."""
    from sparsedrive import image_pyramid

    words.view = lambda x, shape, dtype: x.view(dtype).reshape(shape)
    monkeypatch.setattr(image_pyramid, "T", words)
    x = np.random.default_rng(692).integers(256, size=(1, 64, 176, 256), dtype=np.uint8)
    src = native(x)
    pad = 115
    data = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)), constant_values=pad)
    ref = np.lib.stride_tricks.sliding_window_view(data, (3, 3), axis=(1, 2)).transpose(0, 1, 2, 4, 5, 3)
    window = np.empty((6, 3 * 64 * 256), dtype=np.uint8)
    for worker in range(4):
        for strip in range(11):
            for step in range(6):
                image_pyramid.strip_row.orig_func(window, (src,), worker, strip, step, pad)
            for phase in range(4):
                start = 16 * worker + phase
                rows = ref[:, start : start + 16 : 4, strip * 16 : strip * 16 + 16]
                actual = unpack(window[phase : phase + 3], 4, 16, 9 * 256)
                np.testing.assert_array_equal(actual, rows.reshape(actual.shape))
