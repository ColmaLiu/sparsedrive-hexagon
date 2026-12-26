"""Exercise both motion attention widths, including a short last tile."""

import os

import numpy as np
import pytest

from sparsedrive.dense import tiles
from sparsedrive.motion_attention import small_attention
from tilelang.hexagon.runtime.session import Session


def example(objects, first=832, stop=901):
    rng = np.random.default_rng(71 + objects)
    n, count = (512, 51) if objects else (256, 10)

    def data(*shape):
        return rng.standard_normal(shape, dtype="f")

    x, pos = data(901, 256), data(901, 256)
    key, kp = data(count, 256), data(count, 256)
    params = []
    for rows, cols in [(n, n)] * 4 + [(n, 256), (256, n)]:
        params.append(((data(rows, cols) / np.float32(cols**0.5)).astype("e"), data(rows) * 0.05))
    gain, bias = 1 + data(256) * 0.1, data(256) * 0.1
    raw = [np.full_like(x, np.nan), x, pos, key, kp]
    for w, b in params:
        raw.extend((tiles(w), b))
    raw.extend((gain, bias, first, stop))

    def half(a):
        return a.astype("e").astype("f")

    def project(a, which):
        w, b = params[which]
        return half(half(a) @ w.astype("f").T) + b

    def combine(a, b):
        return np.concatenate((a, b), axis=1) if objects else a + b

    def heads(a, which):
        return half(project(a, which)).reshape(len(a), 8, -1).transpose(1, 0, 2)

    skip = combine(x[first:stop], pos[first:stop])
    q, k = heads(skip, 0), heads(combine(key, kp), 1)
    v = heads(project(key, 4) if objects else key, 2)

    def finish(mix):
        y = project(half(mix).transpose(1, 0, 2).reshape(stop - first, n), 3)
        y = project(y + skip, 5) if objects else y + x[first:stop]
        return (y - y.mean(axis=1, keepdims=True)) / np.sqrt(y.var(axis=1, keepdims=True) + 1e-5) * gain + bias

    logits = half(q @ k.transpose(0, 2, 1)) * np.float32(q.shape[-1] ** -0.5)
    mass = np.exp(logits - logits.max(axis=2, keepdims=True))
    expected = finish(half(mass / mass.sum(axis=2, keepdims=True)) @ v)
    return raw, expected, (q, k, v), finish


@pytest.mark.parametrize("objects", [False, True])
def test_motion_attention_reference(objects):
    import torch
    from torch.nn.functional import scaled_dot_product_attention

    _, expected, heads, finish = example(objects)
    mix = scaled_dot_product_attention(*(torch.from_numpy(t).double() for t in heads))
    reference = finish(mix.numpy())
    assert np.linalg.norm(expected - reference) < 0.002 * np.linalg.norm(reference)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_motion_attention_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    branches = (False, True)
    with Session([(small_attention(objects, workers), [0]) for objects in branches]) as s:
        for objects, kernel in zip(branches, s.kernels, strict=True):
            raw, expected, _, _ = example(objects)
            buffers = []
            for a in raw[:-2]:
                buf = s.buffer(a.nbytes)
                buf.write(a)
                buffers.append(buf)
            first, stop = raw[-2:]
            kernel(*buffers, first, stop)
            y = np.frombuffer(buffers[0].read(), "f").reshape(901, 256)
            assert np.isnan(y[:first]).all()
            assert np.linalg.norm(y[first:stop] - expected) < 0.003 * np.linalg.norm(expected)
            for buf in buffers:
                buf.free()
