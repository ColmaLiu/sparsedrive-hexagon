"""Stable ordering and exact position scaling for the temporal banks."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

from sparsedrive import common
from sparsedrive.common import position_scale, top
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels


@T.prim_func
def select_rows(
    scores: T.Tensor((900,), "float32"),
    xyz: T.Tensor((900, 3), "float32"),
    scale: T.Tensor((900,), "float32"),
    indices: T.Tensor((900,), "int32"),
    n: T.int32,
    keep: T.int32,
):
    with T.Kernel(1):
        order = T.alloc_shared((900,), "int32")
        position_scale(xyz, scale, 900, 3)
        top(scores, order, indices, n, keep)


def sample():
    rng = np.random.default_rng(650)
    scores = rng.integers(-8, 8, size=900).astype("f")
    xyz = np.ldexp(rng.uniform(-1, 1, size=(900, 3)).astype("f"), rng.integers(0, 124, (900, 3)))
    xyz[:3] = [[0, 0, 0], [1024, -2048, 1], [-2048.25, 0, 0]]
    peak = np.maximum(np.abs(xyz).max(axis=1), 1024).astype("d")
    return scores, xyz, np.exp2(np.minimum(110, np.ceil(np.log2(peak / 1024)))).astype("f")


def test_selection(monkeypatch):
    ((_, src, *_),) = lower_kernels([(select_rows, [2, 3])])
    assert "while (" in src
    scores, xyz, ref = sample()
    np.testing.assert_array_equal(ref[:3], [1, 2, 4])
    # Execute the scalar macro bodies directly with ordinary Python loops.
    loops = SimpleNamespace(serial=range, alloc_local=np.empty, float32=np.float32, abs=abs)
    monkeypatch.setattr(common, "T", loops)
    monkeypatch.setattr(common, "_sink", common._sink.orig_func)
    actual = np.empty_like(ref)
    position_scale.orig_func(xyz, actual, len(xyz), 3)
    np.testing.assert_array_equal(actual, ref)
    for n, keep in [(1, 1), (33, 33), (900, 600), (899, 50), (900, 900)]:
        order = np.empty(n, dtype="i")
        indices = np.empty(keep, dtype="i")
        top.orig_func(scores, order, indices, n, keep)
        np.testing.assert_array_equal(indices, np.argsort(-scores[:n], kind="stable")[:keep])


@pytest.mark.parametrize("start, size, width", [(0, 3, 128), (3, 3, 32), (6, 2, 32), (8, 3, 64)])
def test_anchor_input(monkeypatch, start, size, width):
    loops = SimpleNamespace(
        serial=range, alloc_shared=np.empty, clear=lambda x: x.fill(0), copy=lambda x, y: np.copyto(y, x), float32=np.float32, abs=abs
    )
    monkeypatch.setattr(common, "T", loops)
    monkeypatch.setattr(common, "position_scale", position_scale.orig_func)
    _, xyz, scale = sample()
    boxes = np.arange(11 * 35, dtype="f").reshape(35, 11)
    boxes[:, :3] = xyz[:35]
    tile = np.empty((32, width), dtype="e")
    common.anchor_input.orig_func(tile, np.empty(32, dtype="f"), boxes, 32, 35, 32, width, start, size)
    expected = np.zeros_like(tile)
    expected[:3, :size] = boxes[32:, start : start + size] / (scale[32:35, None] if start == 0 else 1)
    np.testing.assert_array_equal(tile, expected)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_selection_device():
    scores, xyz, ref = sample()
    with Session([(select_rows, [2, 3])]) as session:
        for n, keep in [(1, 1), (33, 33), (900, 600), (899, 50), (900, 900)]:
            scale, idx = session.kernels[0](scores, xyz, n, keep)
            np.testing.assert_array_equal(scale.numpy(), ref)
            np.testing.assert_array_equal(idx.numpy()[:keep], np.argsort(-scores[:n], kind="stable")[:keep])


@pytest.mark.parametrize("width", [1, 2, 10, 24, 31, 32, 33, 40, 64])
def test_prediction(monkeypatch, width):
    ops = SimpleNamespace(
        alloc_shared=np.empty,
        make_tensor_from_addr=lambda data, shape: np.frombuffer(data, dtype="f").reshape(shape),
        copy=lambda x, y: np.copyto(y, x),
        serial=range,
        Parallel=range,
    )
    monkeypatch.setattr(common, "T", ops)
    rng = np.random.default_rng(732)
    out = np.full((71, width), -1, "f")
    values = rng.normal(size=(64, 64)).astype("e")
    bias = rng.normal(size=64).astype("f")
    common.prediction.orig_func(out, values, bias, 64, 71, width)
    assert (out[:64] == -1).all()
    np.testing.assert_array_equal(out[64:], (values + bias)[:7, :width])
