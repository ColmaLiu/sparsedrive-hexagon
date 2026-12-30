"""Packed INT8 tiles and camera offsets."""

import numpy as np
import pytest

from sparsedrive.image import LEVELS
from sparsedrive.image_residual import fixed_point, native, unpack


def test_four_pixel_tiles():
    x = np.random.default_rng(0).integers(256, size=(2, 16, 44, 256), dtype=np.uint8)
    t = native(x)
    assert t.shape == (2, 11, 8, 16, 32, 4)
    np.testing.assert_array_equal(t[0, 1, 1, 0], x[0].reshape(-1, 256)[64:68, 32:64].T)
    np.testing.assert_array_equal(unpack(t, 16, 44, 256), x)


def test_fixed_point_bounds():
    codes = np.full((2, 2304), -127, dtype=np.int8)
    scale = np.array([0.001, 0.0001])
    mult, bias, skip, shift = fixed_point(codes, scale, np.array([10.0, -10.0]), 1.3).astype(np.int64)
    assert (mult > 0).all() and (mult <= 65535).all()
    assert (mult * 2304 * 127 * 255 + abs(bias) + skip * 255 < 2**31).all()
    assert (abs((1 << shift) * scale - mult) <= 0.5).all()
    with pytest.raises(ValueError):
        fixed_point(codes, np.ones(2) * 100, np.zeros(2), 1.0)


@pytest.mark.parametrize("level", range(2, 6))
def test_padded_stage_geometry(level):
    from sparsedrive.image_residual import geometry
    from sparsedrive.image_pyramid import lateral_size

    h, w, n, c, projection, block = geometry(level)
    assert (h, w) == LEVELS[level - 2]
    assert projection <= block
    assert projection == (c + 16) * (4 * n + n)
    assert block == n * (4 * n + 16) + n * (9 * n + 16) + 4 * n * (n + 20) + 2048
    x = np.random.default_rng(1).integers(256, size=(1, h, w, 256), dtype=np.uint8)
    tiles = native(x)
    assert tiles.nbytes == lateral_size(level)
    np.testing.assert_array_equal(x, unpack(tiles, h, w, 256))
    if level == 5:
        assert not unpack(tiles, h, 24, 256)[:, :, 22:].any()


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("rank", [0, 1])
def test_camera_offsets(batched, rank):
    from sparsedrive.image_packed import PackedEncoder
    from sparsedrive.image import PIXELS, STARTS
    from sparsedrive.image_pyramid import lateral_size

    class Buffer:
        def __init__(self, size):
            self.nbytes = size

        def at(self, offset, size):
            assert offset % 128 == 0 and 0 < size <= self.nbytes - offset
            return self, offset, size

    encoder = PackedEncoder.__new__(PackedEncoder)
    encoder.dual = True
    encoder.batched = batched
    encoder.fn = range(8 if batched else 9)
    encoder.stem = ()
    encoder.res = encoder.pyr = {i: () for i in range(2, 6)}
    encoder.rgb = Buffer(6 * encoder.rgb_bytes)
    encoder.arena = Buffer(6 * PIXELS * encoder.pixel_bytes)
    encoder.q = {name: (1.0, 0) for name in ("pixel_rgb", "pool", "l2", "l3", "l4", "l5")}
    encoder.backbone = {i: Buffer(6 * lateral_size(i) * (1 << (i - 2))) for i in range(2, 6)}
    encoder.scratch = [(Buffer(lateral_size(2)), Buffer((3 if batched else 1) * lateral_size(3))) for _ in range(2)]
    with pytest.raises(ValueError):
        encoder.stages(3)
    stages = [stage for i in range(3) for stage in encoder.stages(i)]
    prefix = ["stem", "c2"] if batched else ["stem", "c2", "c3", "c4"]
    suffix = ["p3", "p2"] if batched else ["p5", "p4", "p3", "p2"]
    middle = ["c3", "c4", "c5", "p54"] if batched else ["c5"]
    assert [n for n, _ in stages] == prefix * 3 + middle + suffix * (1 if batched else 3)

    def args(i):
        fn, owner, operands = stages[i][1][rank]
        assert owner == rank
        return fn, operands

    def group(level):
        buf = encoder.backbone[level]
        return buf, rank * (buf.nbytes // 2), buf.nbytes // 2

    def pixels(view, level, size):
        return encoder.arena, ((rank * 3 + view) * PIXELS + STARTS[level - 2]) * encoder.pixel_bytes, size * encoder.pixel_bytes

    offset = len(prefix) * 3
    _, c5 = args(offset + 2 * int(batched))
    assert c5[:2] == (group(4), group(5))
    if batched:
        _, c3 = args(offset)
        assert c3[:2] == (group(2), group(3))
        _, c4 = args(offset + 1)
        assert c4[:2] == (group(3), group(4))
        fn, pair = args(offset + 3)
        assert fn == 5 and pair[:2] == (group(5), group(4))
        assert pair[2] == (encoder.scratch[rank][0], 0, 3 * lateral_size(4))
        assert pair[3:6] == tuple(pixels(i, 4, 880) for i in range(3))
        hi = pair[2]
        for step, level in enumerate((3, 2)):
            fn, data = args(offset + len(middle) + step)
            assert fn == 6 + step
            assert data[:2] == (group(level), hi)
            assert data[2] == (encoder.scratch[rank][level % 2], 0, (3 if level == 3 else 1) * lateral_size(level))
            assert data[3:6] == tuple(pixels(i, level, np.prod(LEVELS[level - 2])) for i in range(3))
            hi = data[2]
    for view in range(3):
        _, stem = args(len(prefix) * view)
        assert stem[0] == (encoder.rgb, (rank * 3 + view) * encoder.rgb_bytes, encoder.rgb_bytes)
        if batched:
            continue
        for step in range(len(suffix)):
            fn, data = args(offset + len(middle) + len(suffix) * view + step)
            i = len(suffix) - 1 - step
            assert fn == len(encoder.fn) - 1 - i
            assert data[-2] == pixels(view, i + 2, np.prod(LEVELS[i]))
            assert data[1][0] is not data[-3][0]
