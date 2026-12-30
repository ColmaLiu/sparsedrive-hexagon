"""Compare row dispatch against independent NumPy ranking and state updates."""

import os

import numpy as np
import pytest

from sparsedrive.perception import OPS
from sparsedrive.projection import rows_kernel
from tilelang.hexagon.runtime.session import Session


def examples():
    rng = np.random.default_rng(106)
    n, k = 900, 600

    def data(*dims):
        return rng.standard_normal(dims, dtype="f")

    def case(name, out, *args, rows=n, width=256, keep=0, start=0, count=None):
        inputs = list(args) + [args[0]] * (5 - len(args))
        call = [np.zeros_like(out), *inputs, OPS.index(name), rows, width, keep, start, count or rows]
        return name, call, np.ascontiguousarray(out)

    x = data(n, 256)
    b, c = data(256), data(256)
    norm = (x - x.mean(axis=1, keepdims=True)) / np.sqrt(x.var(axis=1, keepdims=True) + 1e-5)
    yield case("Norm", norm * b + c, x, b, c)
    delta = data(n, 256)
    yield case("Add", x + delta, x, delta)
    points, offsets, factors = data(100, 40), data(100, 40), data(40)
    yield case("Refine", points + offsets * factors, points, offsets, factors, rows=100, width=40)
    pose = np.zeros(32, "f")
    pose[:16] = np.array([[0, 1, 0, 5], [-1, 0, 0, -1], [0, 0, 1, 3], [0, 0, 0, 1]]).ravel()
    pose[16:20] = [0.5, 0.5, 1, 1]
    transformed = points.reshape(100, 20, 2) @ pose[:16].reshape(4, 4)[:2, :2].T + pose[[3, 7]]
    yield case("Warp", transformed.reshape(100, 40), points, pose, rows=100, width=40)
    boxes = data(k, 11)
    old = boxes.copy()
    old[:, :3] += old[:, 8:] * 0.5
    anchors = old.copy()
    anchors[:, :3] = old[:, [1, 0, 2]] * [1, -1, 1] + [5, -1, 3]
    anchors[:, 6:8] = old[:, [7, 6]] * [-1, 1]
    anchors[:, 8:11] = old[:, [9, 8, 10]] * [1, -1, 1]
    yield case("Warp", anchors, boxes, pose, rows=k, width=11)
    logits = data(n, 10)
    logits[1:8] = 5
    score = logits.max(1)
    index = np.argsort(-score, kind="stable").astype("i")
    yield case("Select", index[:300], logits, width=10, keep=300, count=1)
    previous = data(k, 256)
    insert = np.concatenate((previous, x[index[:300]]))
    yield case("Insert", insert, x, previous, index[:300], pose, keep=k)
    gap = pose.copy()
    gap[18] = 0
    yield case("Insert", x, x, previous, index[:300], gap, keep=k)
    old = np.zeros(2 * k + 1, "f")
    old[:k] = rng.random(k)
    old.view("i")[k:] = np.arange(k + 1) + 2**25
    confidence = 1 / (1 + np.exp(-score))
    confidence[:k] = np.maximum(confidence[:k], old[:k] * np.float32(0.6))
    rank = np.argsort(-confidence, kind="stable")[:k].astype("i")
    scores = np.concatenate([rank.view("f"), confidence])
    yield case("Select", scores, logits, old, pose, width=10, keep=k, start=1, count=1)
    # Compact rows are ordered by source slot. Only survivors from
    # slots 0..32 inherit a floor, regardless of their compact indices.
    live = np.r_[1:8, 13:32:2, 40:87].astype("i")
    assert live.size == 64
    line = np.full((64, 3), -3, "f")
    line[1:8, 2] = 4
    prior = np.linspace(0.1, 1, 33, dtype="f")
    prob = 1 / (1 + np.exp(-line.max(1)))
    prob[:17] = np.maximum(prob[:17], prior[live[:17]] * np.float32(0.6))
    chosen = np.argsort(-prob, kind="stable")[:33].astype("i")
    yield case("Select", np.r_[chosen.view("f"), prob], line, prior, pose, live.astype("f"), rows=64, width=3, keep=33, start=2, count=1)
    ids = np.arange(n + 1, dtype="i") + 2**25
    yield case("Ids", ids, old, pose, width=n + 1, keep=k, count=1)
    yield case("Ids", ids + k, old, gap, width=n + 1, keep=k, count=1)
    yield case("Ids", np.arange(n + 1, dtype="i"), old, np.zeros_like(pose), width=n + 1, keep=k, count=1)
    yield case("Keep", x[rank], x, x, scores, rows=k)
    packed = np.r_[confidence[rank], ids[rank].view("f"), ids[-1:].view("f")]
    yield case("Keep", packed, ids, logits, scores, rows=k, width=0, keep=k)


def test_projection_reference():
    cases = list(examples())
    assert {name for name, _, _ in cases} == set(OPS)
    for name, args, expected in cases:
        if name == "Select":
            assert np.array_equal(expected.view("i")[:7], np.arange(1, 8))
        if name == "Ids":
            assert np.all(np.diff(expected) == 1)
        assert args[0].nbytes == expected.nbytes


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_projection_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(rows_kernel(workers), [0])]) as s:
        for name, args, expected in examples():
            bufs = []
            for a in args[:6]:
                b = s.buffer(a.nbytes)
                b.write(np.ascontiguousarray(a))
                bufs.append(b)
            s.kernels[0](*bufs, *args[6:])
            actual = np.frombuffer(bufs[0].read(), expected.dtype).reshape(expected.shape)
            if name == "Select" and args[-2]:
                keep = args[9]
                np.testing.assert_array_equal(actual.view("i")[:keep], expected.view("i")[:keep])
                np.testing.assert_allclose(actual[keep:], expected[keep:], atol=1e-6)
            elif name == "Keep" and args[8] == 0:
                np.testing.assert_array_equal(actual.view("i")[600:], expected.view("i")[600:])
                np.testing.assert_array_equal(actual[:600], expected[:600])
            elif name in ("Norm", "Refine", "Warp"):
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=1e-5)
            else:
                np.testing.assert_array_equal(actual, expected)
            for buf in bufs:
                buf.free()
