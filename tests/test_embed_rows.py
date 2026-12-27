"""Camera matrix and map anchor embeddings, including the scaled position path."""

import os

import numpy as np
import pytest

from sparsedrive.dense import tiles
from sparsedrive.geometry import embed_rows
from tilelang.hexagon.runtime.session import Session


def example(stride):
    rows = 6 if stride == 16 else 100
    width = 12 if stride == 16 else 40
    rng = np.random.default_rng(512 + stride)
    x = rng.normal(size=(rows, stride)).astype("f")
    if stride == 40:
        x[0] *= 4096
    weights = [(rng.standard_normal((256, k)) / np.sqrt(k)).astype("e") for k in (128, 256)]
    params = rng.normal(0, 0.1, (6, 256)).astype("f")
    params[1::3] += 1
    a = np.zeros((rows, 128), "f")
    a[:, :width] = x[:, :width]
    for i, w in enumerate(weights):
        scale = np.exp2(np.ceil(np.log2(np.maximum(1, abs(a).max(1, keepdims=True) / 1024))))
        product = (a / scale).astype("e").astype("f") @ w.astype("f").T
        a = np.maximum(0, product.astype("e").astype("f") * scale + params[3 * i])
        a = (a - a.mean(1, keepdims=True)) / np.sqrt(a.var(1, keepdims=True) + 1e-5) * params[3 * i + 1] + params[3 * i + 2]
    return [np.zeros_like(a), x, *(tiles(w) for w in weights), params, rows], a


@pytest.mark.parametrize("stride", (16, 40))
def test_embed_reference(stride):
    args, a = example(stride)
    y = (a - args[4][-1]) / args[4][-2]
    np.testing.assert_allclose(y.mean(1), 0, atol=1e-6)
    np.testing.assert_allclose(y.std(1), 1, atol=0.001)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_embed_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(embed_rows(stride, workers), [0]) for stride in (16, 40)]) as s:
        for kernel, stride in zip(s.kernels, (16, 40), strict=True):
            args, ref = example(stride)
            bufs = []
            for x in args[:-1]:
                buf = s.buffer(x.nbytes)
                buf.write(x)
                bufs.append(buf)
            kernel(*bufs, args[-1])
            y = np.frombuffer(bufs[0].read(), "f").reshape(ref.shape)
            assert np.linalg.norm(y - ref) < 0.002 * np.linalg.norm(ref)
