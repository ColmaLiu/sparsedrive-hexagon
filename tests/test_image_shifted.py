"""The padded C2 pitch must preserve every row and the exact image edges."""

from types import SimpleNamespace

import numpy as np

from sparsedrive import image_shifted
from sparsedrive.image_residual import native, unpack


def test_padded_tiles(monkeypatch):
    ops = SimpleNamespace(
        address_of=lambda p: p,
        make_tensor_from_addr=lambda buf, shape, dtype, storage_scope: buf.view(dtype).reshape(shape),
        Parallel=lambda *shape: range(*shape) if len(shape) == 1 else np.ndindex(*shape),
        serial=lambda n, annotations=None: range(n),
        uint32=np.uint32,
    )
    monkeypatch.setattr(image_shifted, "T", ops)
    rng = np.random.default_rng(5)
    x = rng.integers(0, 256, (1, 64, 176, 64), dtype="B")
    expected = np.pad(x, ((0, 0), (0, 0), (0, 4), (0, 0)))
    src = (native(x),)
    padded = np.empty((180, 4096), "B")
    dirty = native(np.pad(x, ((0, 0), (0, 0), (0, 4), (0, 0)), constant_values=255)).reshape(180, 4096)
    for tile in range(180):
        image_shifted.pad_tile.orig_func((padded[tile],), src, tile)
        image_shifted.zero_end.orig_func({(tile + 3) * 4096: dirty[tile]}, tile)
    np.testing.assert_array_equal(unpack(padded, 64, 180, 64), expected)
    np.testing.assert_array_equal(dirty, padded)
    y = rng.integers(0, 256, (1, 64, 180, 256), dtype="B")
    source = (native(y),)
    result = np.empty((176, 16384), "B")
    for tile in range(176):
        image_shifted.compact.orig_func((result[tile],), source, tile)
    np.testing.assert_array_equal(unpack(result, 64, 176, 256), y[:, :, :176])
