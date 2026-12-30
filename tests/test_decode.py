"""Check decoded outputs and the two independent ranking orders."""

import os

import numpy as np
import pytest

from sparsedrive.decode import DECODE, decoding_rows
from tilelang.hexagon.runtime.session import Session


def examples(*, paired=False):
    rng = np.random.default_rng(36)

    def data(*shape):
        return rng.standard_normal(shape, dtype="f")

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def case(name, out, *inputs, serial=False):
        values = list(inputs) + [inputs[0]] * (5 - len(inputs))
        rows, width = out.shape
        args = [np.zeros_like(out), *values, DECODE.index(name), 1 if serial else rows, width, 0, 0, rows]
        return name, [x.copy() if isinstance(x, np.ndarray) else x for x in args], out.copy()

    score, quality = data(900, 10), data(900, 2)
    score[3:7] = 5
    quality[3:7, 0] = [-2, 0, -1, 8]
    ids = np.arange(900, dtype="i") + 2**25
    raw = sigmoid(score.max(1))
    first = np.argsort(-raw, kind="stable")[:300]
    adjusted = raw * sigmoid(quality[:, 0])
    rows = first[np.argsort(-adjusted[first], kind="stable")]
    rank = np.column_stack((rows, adjusted[rows], score[rows].argmax(1), ids[rows].view("f"), raw[first])).astype("f")
    yield case("Rank", rank, score, quality, ids, serial=True)

    boxes, past, tracks = data(900, 11), data(901, 4, 11), np.zeros((901, 4), "f")
    tracks.view("i")[:, 2] = np.arange(901) % 4 + 1
    if paired:
        # Match the compact queue invariants. Alternate missing and
        # present predecessors, with an independent ego history.
        tracks.view("i")[:900:2, 3] = -1
        past[:900:2, :3] = 0
        past[:900, 3] = boxes

    def expand(x):
        return np.concatenate((x[..., :3], np.exp(x[..., 3:6]), np.arctan2(x[..., 6:7], x[..., 7:8]), x[..., 8:]), axis=-1)

    objects = np.zeros((301, 51), "f")
    objects[:300, :10] = expand(boxes[rows])
    objects[:, 10] = tracks.view("i")[np.r_[rows, 900], 2]
    objects[:, 11:] = expand(past[np.r_[rows, 900]]).reshape(301, 40)
    yield case("Objects", objects, rank, boxes, past, tracks)
    offsets, logits = data(900, 6, 12, 2), data(900, 6)
    traj = np.cumsum(offsets[rows], axis=2) + boxes[rows, None, None, :2]
    result = np.column_stack((traj.reshape(300, 144), sigmoid(logits[rows])))
    yield case("Trajectories", result, rank, boxes, offsets, logits)
    cls, anchors = data(300), data(100, 40)
    best = np.argsort(-cls, kind="stable")[:100]
    lines = np.column_stack((anchors[best // 3], sigmoid(cls[best]), best % 3)).astype("f")
    yield case("Lines", lines, cls, anchors, serial=True)
    motion = data(18, 6, 2)
    paths = np.cumsum(motion, axis=1)
    yield case("Paths", paths.reshape(18, 12), motion)

    pose = np.zeros(32, "f")
    pose[21] = 1
    chosen = paths[6:12]
    padded = np.pad(chosen, ((0, 0), (1, 1), (0, 0)), mode="edge")
    padded[:, 0] = 0
    diff = padded[:, 2:] - padded[:, :-2]
    heading = np.arctan2(diff[:, :, 1], diff[:, :, 0])
    heading[np.linalg.norm(chosen[:, -1], axis=1) < 0.5] = np.pi / 2
    size = np.broadcast_to(np.array([4.08, 1.73], "f") * 1.1, chosen.shape)
    ego = np.concatenate((chosen, size, heading[:, :, None]), axis=2).reshape(6, 30)
    yield case("EgoBoxes", ego, paths, pose)

    # A far agent, a stationary overlapping agent, and one just below the gate.
    tracks[:3, 1] = [1, 0.5, 0.49]
    boxes[:3] = 0
    boxes[0, 0] = 1000
    boxes[:3, 7] = 1
    offsets[:3] = 0
    ego[:, :] = np.tile([0, 0, 1, 1, 0], 6)
    flags = np.zeros((900, 6), "f")
    flags[1, :] = 1
    yield case("Collision", flags, ego, boxes, logits, offsets, tracks)
    probs = data(18)
    flags = np.zeros_like(flags)
    flags[77, 3:5] = 1
    confidence = sigmoid(probs)
    confidence[9:11] = 0
    trajectory = chosen[np.argmax(confidence[6:12])]
    final = np.concatenate((confidence, trajectory.ravel()))[None]
    yield case("Choose", final, probs, paths, flags, pose, serial=True)


def test_decoding_reference():
    rows = list(examples())
    assert [name for name, _, _ in rows] == DECODE
    rank = rows[0][2]
    assert np.all(np.diff(rank[:, 1]) <= 0)
    assert np.all(np.diff(rank[:, 4]) <= 0)
    assert rank[0, 0] == 6
    np.testing.assert_array_equal(rank[:, 3].view("i"), rank[:, 0].astype("i") + 2**25)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_decoding_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(decoding_rows(workers), [0])]) as s:
        for name, args, expected in examples():
            buffers = []
            for x in args[:6]:
                buf = s.buffer(x.nbytes)
                buf.write(np.ascontiguousarray(x))
                buffers.append(buf)
            s.kernels[0](*buffers, *args[6:])
            y = np.frombuffer(buffers[0].read(), "f").reshape(expected.shape)
            if name == "Rank":
                np.testing.assert_array_equal(y[:, 3].view("i"), expected[:, 3].view("i"))
            np.testing.assert_allclose(y, expected, atol=1e-5, rtol=2e-5, err_msg=name)
            for buf in buffers:
                buf.free()


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_decoded_objects_device():
    from sparsedrive.decode import decoded_objects

    rows = list(examples(paired=True))
    _, obj, objects = rows[1]
    _, pred, trajectories = rows[2]
    args = [obj[0], pred[0], *obj[1:5], *pred[3:5]]
    with Session([(decoded_objects(4), [0, 1])]) as session:
        buffers = [session.buffer(x.nbytes) for x in args]
        for buf, x in zip(buffers, args):
            buf.write(np.ascontiguousarray(x))
        session.kernels[0](*buffers)
        for buf, expected in zip(buffers, (objects, trajectories)):
            result = np.frombuffer(buf.read(), "f").reshape(expected.shape)
            np.testing.assert_allclose(result, expected, atol=1e-5, rtol=2e-5)


def test_motion_rank_source():
    from sparsedrive.decode import rank_motion
    from tilelang.hexagon.runtime.session import lower_kernels

    src = lower_kernels([(rank_motion(4), [0, 1])])[0][1]
    assert "tl_parallel_for" in src and "TL_HEXAGON_IMPORTED_SOURCE" not in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_motion_selection_device():
    from sparsedrive.decode import rank_motion

    with Session([(rank_motion(4), [0, 1])]) as session:
        ids = np.arange(901, dtype="i") + 2**25
        quality = np.zeros((900, 2), "f")
        quality[::3, 0] = 4
        outputs = [session.buffer(n) for n in (300 * 5 * 4, 928 * 4)]
        inputs = [session.buffer(n) for n in (900 * 10 * 4, quality.nbytes, ids.nbytes)]
        inputs[1].write(quality)
        inputs[2].write(ids)
        # Equal logits preserve the original order. The first omitted
        # score must trigger the full path even at exactly sigmoid(0).
        for count in (0, 300, 301, 900):
            logits = np.full((900, 10), -2, "f")
            logits[:count, 1] = 0
            inputs[0].write(logits)
            session.kernels[0](*outputs, *inputs)
            decoded = np.frombuffer(outputs[0].read(), "f").reshape(300, 5)
            order = np.argsort(-quality[:300, 0], kind="stable")
            np.testing.assert_array_equal(decoded[:, 0], order)
            np.testing.assert_array_equal(decoded[:, 3].view("i"), ids[order])
            select = np.frombuffer(outputs[1].read(), "i")
            np.testing.assert_array_equal(select[:900], np.arange(900) < (900 if count > 300 else 300))
            assert select[900] == 1 and select[901] % 16 == 0
            assert select[901] == (448 if count > 300 else 144)
            np.testing.assert_array_equal(select[902:927].view("uint16"), np.arange(50))

        # Raw logits still distinguish these rows when sigmoid saturates.
        logits[:, 1] = np.arange(900) + 100
        inputs[0].write(logits)
        session.kernels[0](*outputs, *inputs)
        select = np.frombuffer(outputs[1].read(), "i")
        np.testing.assert_array_equal(select[902:927].view("uint16"), np.arange(899, 849, -1))

        # Exercise the low bytes of both sorts and the quality tie-break.
        _, args, expected = next(examples())
        inputs[0].write(args[1])
        inputs[1].write(args[2])
        session.kernels[0](*outputs, *inputs)
        decoded = np.frombuffer(outputs[0].read(), "f").reshape(300, 5)
        np.testing.assert_array_equal(decoded[:, 3].view("i"), expected[:, 3].view("i"))
        np.testing.assert_allclose(decoded, expected, atol=1e-5, rtol=2e-5)
