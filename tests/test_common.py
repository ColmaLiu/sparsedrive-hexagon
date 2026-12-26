"""Stable ordering and exact position scaling for the temporal banks."""

import os

import numpy as np
import pytest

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


def test_selection():
    ((_, src, *_),) = lower_kernels([(select_rows, [2, 3])])
    assert "while (" in src
    scores, xyz, ref = sample()
    np.testing.assert_array_equal(ref[:3], [1, 2, 4])
    assert np.all(np.abs(xyz) / ref[:, None] <= 1024 + (ref[:, None] == 2**110) * 16384)
    assert np.array_equal(np.argsort(-scores, kind="stable"), sorted(range(900), key=lambda i: -scores[i]))


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_selection_device():
    scores, xyz, ref = sample()
    with Session([(select_rows, [2, 3])]) as session:
        for n, keep in [(1, 1), (33, 33), (900, 600), (899, 50), (900, 900)]:
            scale, idx = session.kernels[0](scores, xyz, n, keep)
            np.testing.assert_array_equal(scale.numpy(), ref)
            np.testing.assert_array_equal(idx.numpy()[:keep], np.argsort(-scores[:n], kind="stable")[:keep])
