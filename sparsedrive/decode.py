"""Device ranking, trajectory integration and official collision rescoring."""

import numpy as np

from tilelang.hexagon import language as T

from .common import top, top_probabilities
from .resident import Schedule, Tensor

DECODE = ["Rank", "Objects", "Trajectories", "Lines", "Paths", "EgoBoxes", "Collision", "Choose"]


@T.macro
def _argmax(best, values, offset, n: int):
    best[0] = 0
    for j in T.serial(1, n):
        if values[offset + j] > values[offset + best[0]]:
            best[0] = j


@T.macro
def _rank(y, a, b, c, selection=None, objects: int = 900):
    score = T.make_tensor_from_addr(a.data, (objects * 10,), "float32")
    quality = T.make_tensor_from_addr(b.data, (objects, 2), "float32")
    ids = T.make_tensor_from_addr(c.data, (objects,), "int32")
    out = T.make_tensor_from_addr(y.data, (300, 5), "float32")
    index = T.view(out, dtype="int32")
    order = T.alloc_local((objects,), "int32")
    first = T.alloc_local((300,), "int32")
    second = T.alloc_local((300,), "int32")
    values = T.alloc_local((objects,), "float32")
    adjusted = T.alloc_local((300,), "float32")
    best = T.alloc_local((1,), "int32")
    row = T.alloc_local((1,), "int32")
    peak = T.alloc_local((1,), "float32")
    for i in T.serial(objects):
        peak[0] = score[i * 10]
        for j in T.unroll(1, 10):
            peak[0] = T.max(peak[0], score[i * 10 + j])
        values[i] = T.sigmoid(peak[0])
    if selection is not None:
        top_probabilities(values, order, first, objects, 300)
    else:
        top(values, order, first, objects, 300)
    if selection is not None:
        # The root now holds the strongest omitted object. Collision checks
        # need every object at or above the threshold, even outside top 300.
        fallback = values[order[0]] >= T.float32(0.5)
        for i in T.serial(objects):
            selection[i] = T.if_then_else(fallback, 1, 0)
        for i in T.serial(300):
            selection[first[i]] = 1
        selection[objects] = 1
        # Split the original rows on cache lines of six FP32 logits, the
        # narrowest output. Leave the last group and ego on the second DSP.
        count = T.alloc_local((1,), "int32")
        count[0] = 0
        selection[901] = 304 if objects == 600 else 448
        if not fallback:
            for i in T.serial(objects):
                count[0] += selection[i]
                if selection[i] != 0 and count[0] == 148:
                    selection[901] = ((i + 8) // 16) * 16
    for i in T.serial(300):
        adjusted[i] = values[first[i]] * T.sigmoid(quality[first[i], 0])
    if selection is not None:
        top_probabilities(adjusted, order, second, 300, 300)
    else:
        top(adjusted, order, second, 300, 300)
    for i in T.serial(300):
        row[0] = first[second[i]]
        _argmax(best, score, row[0] * 10, 10)
        out[i, 0] = T.Cast("float32", row[0])
        out[i, 1] = adjusted[second[i]]
        out[i, 2] = T.Cast("float32", best[0])
        index[i, 3] = ids[row[0]]
        # The tracking gate sees the original order, before centerness.
        out[i, 4] = values[first[i]]


@T.macro
def _key_order(out, scores, rows: int, classes: int, count: int):
    # Attention selects by maximum raw logit. The decoded order applies
    # sigmoid and quality, and cache order includes the preceding frame.
    peak = T.alloc_local((rows,), "float32")
    order = T.alloc_local((rows,), "int32")
    for i in T.serial(rows):
        peak[i] = scores[i, 0]
        for j in T.unroll(1, classes):
            peak[i] = T.max(peak[i], scores[i, j])
    top(peak, order, out, rows, count)


@T.macro
def _object_keys(selection, scores, objects: int = 900):
    # The existing 928-word packet has 26 spare words after the split.
    # Send two indices per word so both lanes can gather the same keys.
    ids = T.alloc_local((50,), "int32")
    _key_order(ids, scores, objects, 10, 50)
    for i in T.serial(25):
        selection[902 + i] = ids[2 * i] + 65536 * ids[2 * i + 1]


def rank_motion(workers, *, objects=900):
    @T.prim_func
    def rank(
        decoded: T.Tensor((300, 5), "float32"),
        selection: T.Tensor((928,), "int32"),
        scores: T.Tensor((objects, 10), "float32"),
        quality: T.Tensor((objects, 2), "float32"),
        ids: T.Tensor((objects + 1,), "int32"),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            if worker == 0:
                _rank(decoded, scores, quality, ids, selection, objects)
            if worker == 1:
                _object_keys(selection, scores, objects)

    return rank


@T.macro
def _box(out, r, column, boxes, row):
    for j in T.serial(3):
        out[r, column + j] = boxes[row, j]
        out[r, column + 3 + j] = T.exp(boxes[row, 3 + j])
        out[r, column + 7 + j] = boxes[row, 8 + j]
    out[r, column + 6] = T.atan2(boxes[row, 6], boxes[row, 7])


@T.macro
def _objects(y, a, b, c, d, r, objects: int = 900):
    out = T.make_tensor_from_addr(y.data, (301, 51), "float32")
    rank = T.make_tensor_from_addr(a.data, (300, 5), "float32")
    boxes = T.make_tensor_from_addr(b.data, (objects, 11), "float32")
    past = T.make_tensor_from_addr(c.data, (4 * (objects + 1), 11), "float32")
    track = T.make_tensor_from_addr(d.data, (objects + 1, 4), "int32")
    idx = T.alloc_local((1,), "int32")
    if r == 300:
        idx[0] = objects
        for j in T.serial(10):
            out[r, j] = T.float32(0)
    else:
        idx[0] = T.Cast("int32", rank[r, 0])
        _box(out, r, 0, boxes, idx[0])
    out[r, 10] = T.Cast("float32", track[idx[0], 2])
    for i in T.serial(4):
        _box(out, r, 11 + i * 10, past, 4 * idx[0] + i)


@T.macro
def _path(out, row, start, x, ix, steps: int, cx, cy):
    delta = T.alloc_local((2,), "float32")
    delta[0] = T.float32(0)
    delta[1] = T.float32(0)
    for j in T.serial(steps):
        delta[0] += x[ix, j * 2]
        delta[1] += x[ix, j * 2 + 1]
        out[row, start + j * 2] = cx + delta[0]
        out[row, start + j * 2 + 1] = cy + delta[1]


@T.macro
def _trajectories(y, a, b, c, d, r, objects: int = 900):
    out = T.make_tensor_from_addr(y.data, (300, 150), "float32")
    rank = T.make_tensor_from_addr(a.data, (300, 5), "float32")
    boxes = T.make_tensor_from_addr(b.data, (objects, 11), "float32")
    pred = T.make_tensor_from_addr(c.data, (6 * objects, 24), "float32")
    scores = T.make_tensor_from_addr(d.data, (6 * objects,), "float32")
    row = T.Cast("int32", rank[r, 0])
    for m in T.serial(6):
        j = row * 6 + m
        _path(out, r, 24 * m, pred, j, 12, boxes[row, 0], boxes[row, 1])
        out[r, 144 + m] = T.sigmoid(scores[j])


def decoded_objects(workers, *, capacity=900):
    """Decode ranked boxes and their trajectories in the same output order."""
    if workers != 4:
        raise ValueError("Expected the dual motion schedule")

    @T.prim_func
    def objects(
        out: T.Tensor((301, 51), "float32"),
        traj: T.Tensor((300, 150), "float32"),
        rank: T.Tensor((300, 5), "float32"),
        boxes: T.Tensor((capacity, 11), "float32"),
        past: T.Tensor((4 * (capacity + 1), 11), "float32"),
        track: T.Tensor((capacity + 1, 4), "int32"),
        paths: T.Tensor((6 * capacity, 24), "float32"),
        scores: T.Tensor((6 * capacity,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            # Consecutive output rows stay with one writer. The rank row
            # points to the original agent even after quality rescoring.
            for i in T.serial(75):
                r = worker * 75 + i
                row = T.Cast("int32", rank[r, 0])
                _box(out, r, 0, boxes, row)
                out[r, 10] = T.Cast("float32", track[row, 2])
                # The queue writes the current detection unchanged into
                # its fourth slot. No predecessor means three zero boxes.
                if track[row, 3] < 0:
                    for slot in T.serial(3):
                        for j in T.unroll(10):
                            out[r, 11 + slot * 10 + j] = T.if_then_else(j >= 3 and j < 6, T.float32(1), T.float32(0))
                else:
                    for slot in T.serial(3):
                        _box(out, r, 11 + slot * 10, past, 4 * row + slot)
                for j in T.unroll(10):
                    out[r, 41 + j] = out[r, j]
                _trajectories(traj, rank, boxes, paths, scores, r, capacity)
            if worker == 0:
                _objects(out, rank, boxes, past, track, 300, capacity)

    return objects


@T.macro
def _lines(y, a, b, rows: int):
    out = T.make_tensor_from_addr(y.data, (100, 42), "float32")
    logits = T.make_tensor_from_addr(a.data, (rows * 3,), "float32")
    lines = T.make_tensor_from_addr(b.data, (rows, 40), "float32")
    scores = T.alloc_local((300,), "float32")
    order = T.alloc_local((300,), "int32")
    chosen = T.alloc_local((100,), "int32")
    for i in T.serial(rows * 3):
        scores[i] = T.sigmoid(logits[i])
    top(scores, order, chosen, rows * 3, 100)
    for r in T.serial(100):
        for j in T.serial(40):
            out[r, j] = lines[chosen[r] // 3, j]
        out[r, 40] = scores[chosen[r]]
        out[r, 41] = T.Cast("float32", chosen[r] % 3)


@T.macro
def _vehicle(boxes, path, width, length, heading):
    dx = path[0, 12] - path[0, 0]
    dy = path[0, 13] - path[0, 1]
    stationary = dx * dx + dy * dy < T.float32(0.25)
    for j in T.serial(6):
        left = 2 * j
        right = T.min(left + 4, 12)
        boxes[j, 0] = path[0, left + 2]
        boxes[j, 1] = path[0, left + 3]
        boxes[j, 2] = width
        boxes[j, 3] = length
        boxes[j, 4] = T.if_then_else(stationary, heading, T.atan2(path[0, right + 1] - path[0, left + 1], path[0, right] - path[0, left]))


@T.macro
def _ego_boxes(y, a, b, r):
    ego = T.make_tensor_from_addr(y.data, (6, 6, 5), "float32")
    modes = T.make_tensor_from_addr(a.data, (18, 12), "float32")
    pose = T.make_tensor_from_addr(b.data, (32,), "float32")
    cmd = T.alloc_local((1,), "int32")
    path = T.alloc_local((1, 14), "float32")
    boxes = T.alloc_local((6, 5), "float32")
    _argmax(cmd, pose, 20, 3)
    path[0, 0] = T.float32(0)
    path[0, 1] = T.float32(0)
    for j in T.serial(12):
        path[0, j + 2] = modes[cmd[0] * 6 + r, j]
    _vehicle(boxes, path, T.float32(4.08) * T.float32(1.1), T.float32(1.73) * T.float32(1.1), T.float32(np.pi / 2))
    for i, j in T.grid(6, 5):
        ego[r, i, j] = boxes[i, j]


@T.macro
def _corners(hit, a, b, t):
    # Transform the corners of b into the coordinate frame of a.
    x = b[t, 0] - a[t, 0]
    y = b[t, 1] - a[t, 1]
    c = T.cos(a[t, 4])
    s = T.sin(a[t, 4])
    px = x * c + y * s
    py = y * c - x * s
    u = T.cos(b[t, 4] - a[t, 4])
    v = T.sin(b[t, 4] - a[t, 4])
    for i, j in T.grid(2, 2):
        w = T.Cast("float32", 2 * i - 1) * b[t, 2]
        length = T.Cast("float32", 2 * j - 1) * b[t, 3]
        xx = px + T.float32(0.5) * (u * w - v * length)
        yy = py + T.float32(0.5) * (v * w + u * length)
        if T.abs(xx) <= a[t, 2] * T.float32(0.5) and T.abs(yy) <= a[t, 3] * T.float32(0.5):
            hit[0] = 1


@T.macro
def _collision(y, a, b, c, d, e, r, objects: int = 900):
    out = T.make_tensor_from_addr(y.data, (objects, 6), "float32")
    ego = T.make_tensor_from_addr(a.data, (36, 5), "float32")
    boxes = T.make_tensor_from_addr(b.data, (objects, 11), "float32")
    scores = T.make_tensor_from_addr(c.data, (6 * objects,), "float32")
    pred = T.make_tensor_from_addr(d.data, (6 * objects, 24), "float32")
    track = T.make_tensor_from_addr(e.data, (objects + 1, 4), "float32")
    mode = T.alloc_local((1,), "int32")
    path = T.alloc_local((1, 14), "float32")
    other = T.alloc_local((6, 5), "float32")
    vehicle = T.alloc_local((6, 5), "float32")
    hit = T.alloc_local((1,), "int32")
    if track[r, 1] >= T.float32(0.5):
        _argmax(mode, scores, r * 6, 6)
        path[0, 0] = boxes[r, 0]
        path[0, 1] = boxes[r, 1]
        _path(path, 0, 2, pred, r * 6 + mode[0], 6, boxes[r, 0], boxes[r, 1])
        _vehicle(other, path, T.exp(boxes[r, 3]), T.exp(boxes[r, 4]), T.atan2(boxes[r, 6], boxes[r, 7]))
        for m in T.serial(6):
            hit[0] = 0
            for t in T.serial(6):
                if hit[0] == 0:
                    for j in T.serial(5):
                        vehicle[t, j] = ego[m * 6 + t, j]
                        # Both offsets use the first box of the second ego mode.
                        if r == 0 and m == 0 and t < 2:
                            angle = ego[6, j]
                            offset = T.if_then_else(t == 0, T.cos(angle), T.sin(angle))
                            vehicle[t, j] += T.float32(0.5) * offset
                    _corners(hit, vehicle, other, t)
                    if hit[0] == 0:
                        _corners(hit, other, vehicle, t)
            out[r, m] = T.Cast("float32", hit[0])
    else:
        for m in T.unroll(6):
            out[r, m] = T.float32(0)


@T.macro
def _choose(y, a, b, c, d, objects: int = 900):
    out = T.make_tensor_from_addr(y.data, (30,), "float32")
    scores = T.make_tensor_from_addr(a.data, (18,), "float32")
    paths = T.make_tensor_from_addr(b.data, (18, 12), "float32")
    flags = T.make_tensor_from_addr(c.data, (objects, 6), "float32")
    pose = T.make_tensor_from_addr(d.data, (32,), "float32")
    cmd = T.alloc_local((1,), "int32")
    best = T.alloc_local((1,), "int32")
    mask = T.alloc_local((1,), "int32")
    raw = T.alloc_local((18,), "float32")
    _argmax(cmd, pose, 20, 3)
    mask[0] = 0
    for i, m in T.grid(objects, 6):
        if flags[i, m] != 0:
            mask[0] = mask[0] | (1 << m)
    if mask[0] == 63:
        mask[0] = 0
    for i in T.serial(18):
        penalized = i // 6 == cmd[0] and (mask[0] & (1 << (i % 6))) != 0
        raw[i] = scores[i] - T.if_then_else(penalized, T.float32(999), T.float32(0))
        out[i] = T.if_then_else(raw[i] < T.float32(-89), T.float32(0), T.sigmoid(raw[i]))
    _argmax(best, raw, cmd[0] * 6, 6)
    for i in T.serial(12):
        out[18 + i] = paths[cmd[0] * 6 + best[0], i]


def decoding_rows(workers, *, capacity=900):
    @T.prim_func
    def decode(
        y: T.Tensor((1,), "float32"),
        a: T.Tensor((1,), "float32"),
        b: T.Tensor((1,), "float32"),
        c: T.Tensor((1,), "float32"),
        d: T.Tensor((1,), "float32"),
        e: T.Tensor((1,), "float32"),
        op: T.int32,
        rows: T.int32,
        n: T.int32,
        k: T.int32,
        start: T.int32,
        count: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            # Keep dispatch inside the worker grid during loop unswitching.
            action = T.alloc_local((1,), "int32")
            action[0] = op
            if action[0] == 0:
                if worker == 0:
                    _rank(y, a, b, c, None, capacity)
            elif action[0] == 3:
                if worker == 0:
                    if k == 64:
                        _lines(y, a, b, 64)
                    elif k == 80:
                        _lines(y, a, b, 80)
                    else:
                        _lines(y, a, b, 100)
            elif action[0] == 7:
                if worker == 0:
                    _choose(y, a, b, c, d, capacity)
            else:
                for block in T.serial(T.ceildiv(rows, workers)):
                    r = block * workers + worker
                    if r < rows:
                        if action[0] == 1:
                            _objects(y, a, b, c, d, r, capacity)
                        if action[0] == 2:
                            _trajectories(y, a, b, c, d, r, capacity)
                        if action[0] == 4:
                            paths = T.make_tensor_from_addr(y.data, (18, 12), "float32")
                            offsets = T.make_tensor_from_addr(a.data, (18, 12), "float32")
                            _path(paths, r, 0, offsets, r, 6, T.float32(0), T.float32(0))
                        if action[0] == 5:
                            _ego_boxes(y, a, b, r)
                        if action[0] == 6:
                            _collision(y, a, b, c, d, e, r, capacity)

    return decode


def compact_decode(workers):
    return decoding_rows(workers, capacity=600)


def compact_objects_output(workers):
    return decoded_objects(workers, capacity=600)


def compact_rank(workers):
    return rank_motion(workers, objects=600)


class Decoding(Schedule):
    def op(self, name, rows, cols, *inputs, serial=False):
        args = inputs + (inputs[0],) * (5 - len(inputs))
        y = Tensor(rows, cols)
        # Decode 100 line-class pairs even when fewer lines survive.
        lines = inputs[0].rows if name == "Lines" else 0
        self.call(
            (compact_decode if self.compact else decoding_rows,),
            0,
            y,
            *args,
            DECODE.index(name),
            1 if serial else rows,
            cols,
            lines,
            0,
            rows,
        )
        return y

    def build(self, *, paired=False):
        self.tag = "decoded"
        x = self.p.exports
        boxes = x["det.prediction.5"]
        self.compact = boxes.rows == 600
        motion = x["joint.0.prediction.0"]
        score = x["joint.0.classification.0"]
        tracks = self.p.state["tracks"][1]
        history = self.p.state["boxes"][1]
        rank = self.op("Rank", 300, 5, x["det.classification.5"], x["det.quality.5"], x["det.instance_id"], serial=True)
        if paired:
            objs, traj = Tensor(301, 51), Tensor(300, 150)
            self.call(
                (compact_objects_output if self.compact else decoded_objects,), 0, objs, traj, rank, boxes, history, tracks, motion, score
            )
        else:
            objs = self.op("Objects", 301, 51, rank, boxes, history, tracks)
            traj = self.op("Trajectories", 300, 150, rank, boxes, motion, score)
        lines = self.op("Lines", 100, 42, x["map.classification.5"], x["map.prediction.5"], serial=True)
        paths = self.op("Paths", 18, 12, x["joint.1.prediction.0"])
        ego = self.op("EgoBoxes", 6, 30, paths, self.p.pose)
        flags = self.op("Collision", boxes.rows, 6, ego, boxes, score, motion, tracks)
        chosen = self.op("Choose", 1, 30, x["joint.1.classification.0"], paths, flags, self.p.pose)
        self.results = dict(rank=rank, objects=objs, traj=traj, lines=lines, paths=paths, chosen=chosen)
        return self.finish()


def unpack(values, length):
    """Restore the public shapes, including the growing queue axis."""
    if not 1 <= length <= 4:
        raise ValueError("Invalid queue length")
    rank = values["rank"]
    boxes = values["objects"]
    traj = values["traj"]
    lines = values["lines"]
    chosen = values["chosen"].ravel()
    history = boxes[:, 11:].reshape(301, 4, 10)[:, -length:]
    return dict(
        boxes_3d=boxes[:300, :10],
        scores_3d=rank[:, 1],
        labels_3d=rank[:, 2].astype(np.int64),
        cls_scores=rank[:, 4],
        instance_ids=rank[:, 3].view(np.int32).astype(np.int64),
        vectors=lines[:, :40].reshape(100, 20, 2),
        scores=lines[:, 40],
        labels=lines[:, 41].astype(np.int64),
        trajs_3d=traj[:, :144].reshape(300, 6, 12, 2),
        trajs_score=traj[:, 144:],
        planning=values["paths"].reshape(3, 6, 6, 2),
        planning_score=chosen[:18].reshape(3, 6),
        final_planning=chosen[18:].reshape(6, 2),
        anchor_queue=history[:300],
        period=boxes[:300, 10].astype(np.int64),
        ego_anchor_queue=history[300:],
        ego_period=boxes[300:, 10].astype(np.int64),
    )
