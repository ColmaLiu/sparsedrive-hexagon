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
@pytest.mark.parametrize("width", [22, 44, 88, 176])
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
