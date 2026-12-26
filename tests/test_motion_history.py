"""Track matching, chronological compaction and masked temporal attention."""

import os

import numpy as np
import pytest

from sparsedrive.motion_history import BEGIN, INDEX, SLOT, attend_history, encode_past, prepare_slots, update_queue
from tilelang.hexagon.runtime.session import Session


def sample(first=448, stop=901, valid=True, continuous=True):
    rng = np.random.default_rng(36)

    def data(*shape):
        return rng.normal(size=shape).astype("f")

    tracks = np.zeros((901, 4), "f")
    index = np.full(INDEX, -1, "i")
    features = np.zeros((3604, 256), "f")
    boxes = np.zeros((3604, 11), "f")
    past = np.zeros((2703, 11), "f")
    scores = data(900, 10)
    ids = np.arange(901, dtype="i")
    previous = np.zeros_like(tracks)
    previous.view("i")[:, 0] = np.roll(ids, 73)
    previous.view("i")[:, 2] = rng.integers(1, 5, size=901)
    previous[:, 1] = rng.random(901)
    # Repeated ID, exact threshold, wraparound in the hash table, and a
    # match on the other side of a partition, including IDs beyond 2**24.
    ids[first : first + 4] = [2047, 4095, 33556479, 6143]
    previous.view("i")[:6, 0] = [2047, 2047, 2047, 4095, 33556479, 6143]
    previous[:6, 1] = [0.2, 0.4, 0.9, 0.3, 0.21, 0.2]
    pose = np.zeros(32, "f")
    pose[:16] = np.array([[0, -1, 0, 2], [1, 0, 0, 1], [0, 0, 1, -1], [0, 0, 0, 1]]).ravel()
    pose[18:20] = continuous, valid
    return [
        tracks,
        index,
        features,
        boxes,
        past,
        scores,
        ids,
        previous,
        data(901, 256),
        data(901, 11),
        data(3604, 256),
        data(3604, 11),
        first,
        stop,
        pose,
    ]


def reference(args):
    tracks, index, features, boxes, past = [a.copy() for a in args[:5]]
    scores, ids, prev, x, now, old_x, old_boxes, first, stop, pose = args[5:]
    transform = pose[:16].reshape(4, 4)
    prev_ids = prev.view("i")[:900, 0]
    rows = np.arange(first, stop)
    for r in rows:
        if r == 900:
            src = r if pose[19] else -1
            identity, score = -1, 1
        else:
            matches = np.flatnonzero((prev_ids == ids[r]) & (prev[:900, 1] > np.float32(0.2)))
            src = matches[0] if pose[19] and matches.size else -1
            identity, score = ids[r], 1 / (1 + np.exp(-scores[r].max()))
        length = min(4, prev.view("i")[src, 2] + 1) if src >= 0 and (r != 900 or pose[18]) else 1
        tracks.view("i")[r, [0, 2, 3]] = identity, length, src
        tracks[r, 1] = score
        features[4 * r + 3] = x[r]
        boxes[4 * r + 3] = now[r]
        if src >= 0:
            history = slice(4 * src + 1, 4 * src + 4)
            features[4 * r : 4 * r + 3] = old_x[history]
            a = old_boxes[history]
            b = boxes[4 * r : 4 * r + 3]
            b[:, :3] = a[:, :3] @ transform[:3, :3].T + transform[:3, 3]
            b[:, 3:6] = a[:, 3:6]
            b[:, [7, 6]] = a[:, [7, 6]] @ transform[:2, :2].T
            b[:, 8:] = a[:, 8:] @ transform[:3, :3].T

    lengths = tracks.view("i")[:, 2]
    order = rows[np.argsort(lengths[rows] == 1, kind="stable")]
    begin = np.r_[0, np.cumsum(lengths[order])]
    slots = np.array([4 * (r + 1) - i for r in order for i in range(lengths[r], 0, -1)])
    history = slots[slots % 4 != 3]
    index[:3] = len(history), np.count_nonzero(lengths[order] > 1), len(order)
    index[32 : 32 + len(order)] = order
    index[BEGIN : BEGIN + len(begin)] = begin
    index[SLOT : SLOT + len(slots)] = slots
    past[: len(history)] = boxes[history]
    return tracks, index, features, boxes, past


def test_track_order_reference():
    state, index, _, boxes, past = reference(sample())
    np.testing.assert_array_equal(state.view("i")[448:452, 3], [1, 3, 4, -1])
    assert index[2] == 453 and index[32] == 448
    np.testing.assert_array_equal(past[0], boxes[index[SLOT]])
    assert reference(sample(0, 448, valid=False))[1][0] == 0
    assert reference(sample(continuous=False))[0].view("i")[900, 2] == 1


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_track_order_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(update_queue(workers), list(range(5)))]) as s:
        for args in (sample(), sample(0, 448, valid=False), sample(0, 901, continuous=False)):
            expected = reference(args)
            bufs = []
            for a in args:
                if isinstance(a, int):
                    bufs.append(a)
                else:
                    b = s.buffer(a.nbytes)
                    b.write(a)
                    bufs.append(b)
            s.kernels[0](*bufs)
            for j, a in enumerate(expected):
                y = np.frombuffer(bufs[j].read(), a.dtype).reshape(a.shape)
                if j == 0:
                    np.testing.assert_array_equal(y.view("i")[:, [0, 2, 3]], a.view("i")[:, [0, 2, 3]])
                    np.testing.assert_allclose(y[:, 1], a[:, 1], atol=1e-6)
                else:
                    np.testing.assert_array_equal(y, a)
            for b in bufs:
                if not isinstance(b, int):
                    b.free()


def _projected_history(first, stop):
    """Dense per-track attention is independent of the kernel's packed order."""
    from sparsedrive.dense import tiles

    rng = np.random.default_rng(38)
    args = sample(first, stop)
    state, index, history, _, _ = reference(args)
    x = args[8]
    pos = rng.normal(size=x.shape).astype("f")
    past = rng.normal(size=(2703, 256)).astype("f")
    scratch = np.zeros((928 * 4, 512), "e")
    panel = [scratch, scratch.copy(), history, pos, past, index]
    result = [np.zeros_like(x), x, pos, scratch, scratch.copy(), index]

    def linear(dst, n, k):
        w = (rng.standard_normal((n, k)) / np.sqrt(k)).astype("e")
        b = rng.standard_normal(n).astype("f") * 0.1
        dst.extend((tiles(w), b))

        def apply(a):
            product = a.astype("e").astype("f") @ w.astype("f").T
            return product.astype("e").astype("f") + b

        return apply

    project = linear(panel, 512, 256)
    query, key, value, output = [linear(result, 512, 512) for _ in range(4)]
    merge = linear(result, 256, 512)
    slots = np.arange(3604).reshape(901, 4)
    values = project(history).astype("e")
    embeds = np.zeros_like(history)
    embeds[3::4] = pos
    packed = index[SLOT : SLOT + index[0] + index[2]]
    embeds[packed[packed % 4 != 3]] = past[: index[0]]
    keys = np.concatenate((history, embeds), axis=1).astype("e")
    for base in range(0, index[2], 32):
        selected = packed[index[BEGIN + base] : index[BEGIN + min(base + 32, index[2])]]
        chunk = slice(4 * base, 4 * base + len(selected))
        result[3][chunk] = values[selected]
        if base < index[1]:
            result[4][chunk] = keys[selected]

    skip = np.concatenate((x[first:stop], pos[first:stop]), axis=1)
    count = stop - first
    q = query(skip).reshape(count, 1, 8, 64)
    k = key(keys[slots[first:stop]]).reshape(count, 4, 8, 64)
    v = value(values[slots[first:stop]]).reshape(k.shape)
    score = (q * k).sum(-1) / 8
    length = state.view("i")[first:stop, 2]
    score[np.arange(4)[None, :] < 4 - length[:, None]] = -np.inf
    mass = np.exp(score - score.max(axis=1, keepdims=True))
    mixed = (v * (mass / mass.sum(axis=1, keepdims=True))[..., None]).sum(axis=1)
    expected = np.zeros_like(x)
    expected[first:stop] = merge(output(mixed.reshape(count, 512)) + skip)
    return panel, result, expected


def test_temporal_reference():
    panel, inputs, y = _projected_history(832, 901)
    assert 0 < panel[5][1] < panel[5][2]
    assert np.count_nonzero(y[:832]) == 0
    assert np.isfinite(y).all() and np.linalg.norm(y[832:]) > 1
    np.testing.assert_array_equal(inputs[4][0, :256], panel[2][panel[5][SLOT]].astype("e"))


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_temporal_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    panel, inputs, expected = _projected_history(832, 901)
    kernels = [(prepare_slots(workers), [0, 1]), (attend_history(workers), [0])]
    with Session(kernels) as s:

        def upload(a):
            buf = s.buffer(a.nbytes)
            buf.write(a)
            return buf

        slots = list(map(upload, panel))
        s.kernels[0](*slots)
        for i in range(2):
            got = np.frombuffer(slots[i].read(), "e").reshape(inputs[3 + i].shape)
            for base in range(0, 69, 32):
                if i == 1 and base >= panel[5][1]:
                    continue
                count = panel[5][BEGIN + min(base + 32, 69)] - panel[5][BEGIN + base]
                live = slice(base * 4, base * 4 + count)
                np.testing.assert_allclose(got[live], inputs[3 + i][live], atol=0.002, rtol=0.002)
        output = list(map(upload, inputs[:3]))
        s.kernels[1](*output, *slots[:2], slots[5], *map(upload, inputs[6:]))
        y = np.frombuffer(output[0].read(), "f").reshape(expected.shape)
        assert np.count_nonzero(y[:832]) == 0
        assert np.linalg.norm(y - expected) < 0.003 * np.linalg.norm(expected)


def encodings():
    from sparsedrive.dense import tiles

    rng = np.random.default_rng(113)
    x = rng.normal(size=(2703, 11)).astype("f")
    x[0, :3] *= 4096
    index = np.zeros(INDEX, "i")
    count = index[0] = 85
    for width, start, size, offset in [(128, 0, 3, 0), (32, 3, 3, 128), (32, 6, 2, 160), (64, 8, 3, 192)]:
        weights = (rng.standard_normal((4, width, width)) / np.sqrt(width)).astype("e")
        params = rng.normal(0, 0.1, (12, width)).astype("f")
        params[1::3] += 1
        a = np.zeros((count, width), "f")
        a[:, :size] = x[:count, start : start + size]
        for layer, weight in enumerate(weights):
            bias, gain, shift = params[3 * layer : 3 * layer + 3]
            scale = np.maximum(1, np.exp2(np.ceil(np.log2(np.abs(a).max(axis=1, keepdims=True) / 1024))))
            product = (a / scale).astype("e").astype("f") @ weight.astype("f").T
            a = np.maximum(product.astype("e").astype("f") * scale + bias, 0)
            a = (a - a.mean(1, keepdims=True)) / np.sqrt(a.var(1, keepdims=True) + 1e-5) * gain + shift
        expected = np.zeros((2703, 256), "f")
        expected[:count, offset : offset + width] = a
        yield width, [np.zeros_like(expected), x, np.stack([tiles(w) for w in weights]), params, index, start, size, offset], expected


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_encode_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    widths = [32, 64, 128]
    with Session([(encode_past(w, workers), [0]) for w in widths]) as s:
        for width, args, expected in encodings():
            buffers = []
            for x in args[:5]:
                buf = s.buffer(x.nbytes)
                buf.write(x)
                buffers.append(buf)
            s.kernels[widths.index(width)](*buffers, *args[5:])
            y = np.frombuffer(buffers[0].read(), "f").reshape(expected.shape)
            assert np.linalg.norm(y - expected) < 0.003 * np.linalg.norm(expected)
            np.testing.assert_array_equal(y[expected == 0], 0)
            for buf in buffers:
                buf.free()
