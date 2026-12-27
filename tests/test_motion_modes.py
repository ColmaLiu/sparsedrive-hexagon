"""Check destination encoding and both prediction heads for agent and ego modes."""

import os

import numpy as np
import pytest

from sparsedrive.dense import tiles
from sparsedrive.motion_modes import predict_modes
from tilelang.hexagon.runtime.session import Session


def example(ego, first=0):
    rng = np.random.default_rng(90 + ego)

    def data(*shape):
        return rng.standard_normal(shape, dtype="f")

    width, rows = (12, 18) if ego else (24, 138)
    features, prior = data(901, 256), data(18 if ego else 60, 2) * 10
    inv = np.reciprocal(np.logspace(0, 4, 64, dtype="f"))
    cls, box = data(900, 10), data(900, 11)
    cls[0, :2] = 5
    weights = (data(6, 256, 256) / 16).astype("e")
    params = data(6, 3, 256) * 0.1
    params[:, 1] += 1
    wc, wr = ((data(64, 256) / 16).astype("e") for _ in range(2))
    bc, br = data(64), data(64)
    raw = [
        np.zeros(rows, "f"),
        np.zeros((rows, width), "f"),
        features,
        prior,
        inv,
        cls,
        box,
        np.stack([tiles(w) for w in weights]),
        params,
        tiles(wc),
        bc,
        tiles(wr),
        br,
        first,
        rows,
        width,
    ]

    def linear(values, w, bias):
        return (values.astype("e").astype("f") @ w.astype("f").T).astype("e").astype("f") + bias

    if ego:
        xy, skip = prior, features[900]
    else:
        agent = np.arange(rows) // 6
        xy = prior[6 * cls[agent].argmax(1) + np.arange(rows) % 6]
        theta = np.arctan2(box[agent, 6], box[agent, 7])
        rot = np.exp(1j * theta)
        coords = (xy[:, 0] + 1j * xy[:, 1]) * rot
        xy, skip = np.stack([coords.real, coords.imag], axis=1), features[agent]
    angle = xy[:, ::-1, None] * np.float32(2 * np.pi) * inv
    a = np.stack((np.sin(angle), np.cos(angle)), axis=-1).reshape(rows, 256)
    common = None
    for i, w in enumerate(weights):
        b, gain, bias = params[i]
        a = linear(common if i == 4 else a, w, b)
        if i == 1:
            common = a = a + skip
        else:
            a = np.maximum(a, 0)
            if i < 4:
                a = (a - a.mean(1, keepdims=True)) / np.sqrt(a.var(1, keepdims=True) + 1e-5) * gain + bias
        if i == 3:
            logits = linear(a, wc, bc)[:, 0]
    return raw, (logits, linear(a, wr, br)[:, :width])


@pytest.mark.parametrize("ego", [False, True])
def test_prediction_reference(ego):
    args, (logits, paths) = example(ego)
    assert logits.shape == args[0].shape and paths.shape == args[1].shape
    assert np.isfinite(paths).all() and np.ptp(logits) > 0


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_prediction_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(predict_modes(workers), [0, 1])]) as s:
        for ego, start in [(False, 0), (False, 60), (True, 0)]:
            args, reference = example(ego, start)
            bufs = []
            for x in args[:-3]:
                buf = s.buffer(x.nbytes)
                buf.write(x)
                bufs.append(buf)
            s.kernels[0](*bufs, *args[-3:])
            for result, expected in zip(bufs[:2], reference, strict=True):
                y = np.frombuffer(result.read(), "f").reshape(expected.shape)
                assert np.count_nonzero(y[:start]) == 0
                assert np.linalg.norm(y[start:] - expected[start:]) < 0.004 * np.linalg.norm(expected[start:])
            for buf in bufs:
                buf.free()
