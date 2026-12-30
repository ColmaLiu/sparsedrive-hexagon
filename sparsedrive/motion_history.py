"""Compact four-slot history and project only the keys used in attention."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_output_layout, make_hmx_weight_layout

from .common import anchor_input, anchor_layer, q10_attention
from .dense import anchor_field
from .projection import warp_box

# The compact order table holds counts, row IDs, slot offsets and slot IDs.
PADDED = 928
BEGIN = 32 + PADDED
SLOT = BEGIN + PADDED
INDEX = 5504


@T.macro
def _find(table, previous, key, slot):
    slot[0] = key & 2047
    while T.if_then_else(table[slot[0]] < 0, False, previous[table[slot[0]], 0] != key):
        slot[0] = (slot[0] + 1) & 2047


@T.macro
def _order(index, track, ids, prev, pose, first, stop, selection=None, objects: int = 900):
    old = T.view(prev, dtype="int32")
    out = T.view(track, dtype="int32")
    table = T.alloc_shared((2048,), "int32")
    slot = T.alloc_local((1,), "int32")
    length = T.alloc_local((1,), "int32")
    n = T.alloc_local((1,), "int32")
    count = T.alloc_local((1,), "int32")
    T.fill(table, -1)
    # Search the full previous bank, including tracks from another partition.
    # A duplicate ID keeps the first confident row.
    if pose[19] != 0:
        for r in T.serial(objects):
            if prev[r, 1] > T.float32(0.2):
                _find(table, old, old[r, 0], slot)
                if table[slot[0]] < 0:
                    table[slot[0]] = r

    enabled = T.alloc_local((1,), "int32")
    enabled[0] = 1
    n[0] = 0
    index[2] = stop - first
    for r in T.serial(first, stop):
        if r < objects:
            _find(table, old, ids[r], slot)
            src = table[slot[0]]
            out[r, 0] = ids[r]
            length[0] = T.if_then_else(src < 0, 1, T.min(old[src, 2] + 1, 4))
            out[r, 3] = src
        else:
            out[r, 0] = -1
            track[r, 1] = T.float32(1)
            length[0] = T.if_then_else(pose[19] != 0 and pose[18] != 0, T.min(old[r, 2] + 1, 4), 1)
            out[r, 3] = T.if_then_else(pose[19] != 0, objects, -1)
        out[r, 2] = length[0]
        if selection is not None:
            enabled[0] = selection[r]
        if length[0] > 1 and enabled[0] != 0:
            index[32 + n[0]] = r
            n[0] += 1
    index[1] = n[0]
    for r in T.serial(first, stop):
        if selection is not None:
            enabled[0] = selection[r]
        if out[r, 2] == 1 and enabled[0] != 0:
            index[32 + n[0]] = r
            n[0] += 1

    if selection is not None:
        index[3] = objects + 1
        index[4] = (n[0] - T.if_then_else(stop == objects + 1, 1, 0)) * 6
        # Unselected rows still advance the state but consume no attention slots.
        index[2] = n[0]
        for r in T.serial(first, stop):
            if selection[r] == 0:
                index[32 + n[0]] = r
                n[0] += 1

    count[0] = 0
    for i in T.serial(index[2]):
        index[BEGIN + i] = count[0]
        row = index[32 + i]
        if selection is not None:  # noqa: SIM102 - specialize before the runtime row check
            if row == objects:
                index[3] = i
        for j in T.serial(4 - out[row, 2], 4):
            index[SLOT + count[0]] = row * 4 + j
            count[0] += 1
    index[BEGIN + index[2]] = count[0]
    index[0] = count[0] - index[2]


@T.macro
def _advance(
    wk,
    workers: int,
    tracks,
    index,
    features,
    boxes,
    past,
    scores,
    ids,
    previous,
    x,
    now,
    old_x,
    old_boxes,
    first,
    stop,
    pose,
    selection=None,
    packed=None,
    positions=None,
    pos=None,
    ego=None,
    ego_box=None,
    ego_pos=None,
    objects: int = 900,
):
    if wk == 0:
        _order(index, tracks, ids, previous, pose, first, stop, selection, objects)
    T.sync_grid()
    state = T.view(tracks, dtype="int32")
    # Materialize the lookup chain once, outside the loops that reuse it.
    row = T.alloc_local((1,), "int32")
    peak = T.alloc_local((1,), "float32")
    source = T.alloc_local((1,), "int32")
    for tile in T.serial(T.ceildiv(stop - first, workers)):
        i = tile * workers + wk
        if i < stop - first:
            row[0] = index[32 + i]
            r = row[0]
            # Ordering uses the previous scores. Workers can compute
            # the new scores independently while copying history.
            if r < objects:
                peak[0] = scores[r, 0]
                for k in T.unroll(1, 10):
                    peak[0] = T.max(peak[0], scores[r, k])
                tracks[r, 1] = T.sigmoid(peak[0])
            source[0] = state[r, 3]
            src = source[0]
            for j in T.serial(4):
                s = 4 * r + j
                prev = 4 * src + j + 1
                if j == 3:
                    if selection is None:
                        for k in T.serial(11):
                            boxes[s, k] = now[r, k]
                        for k in T.Parallel(256):
                            features[s, k] = x[r, k]
                    else:
                        if r < objects:
                            for k in T.serial(11):
                                boxes[s, k] = now[r, k]
                            for k in T.Parallel(256):
                                features[s, k] = x[r, k]
                            if i < index[2]:
                                for k in T.Parallel(256):
                                    packed[i, k] = x[r, k]
                                    positions[i, k] = pos[r, k]
                        else:
                            for k in T.serial(11):
                                boxes[s, k] = ego_box[0, k]
                            for k in T.Parallel(256):
                                features[s, k] = ego[0, k]
                                packed[i, k] = ego[0, k]
                                positions[i, k] = ego_pos[0, k]
                elif src < 0:
                    for k in T.serial(11):
                        boxes[s, k] = T.float32(0)
                    for k in T.Parallel(256):
                        features[s, k] = T.float32(0)
                else:
                    warp_box(boxes, s, old_boxes, prev, pose, T.float32(0))
                    for k in T.Parallel(256):
                        features[s, k] = old_x[prev, k]
                if i < index[2] and j < 3 and j >= 4 - state[r, 2]:
                    # Drop the current slot from each preceding row.
                    offset = index[BEGIN + i] - i + j - (4 - state[r, 2])
                    for k in T.serial(11):
                        past[offset, k] = boxes[s, k]


def selected_queue(workers, *, objects=900):
    @T.prim_func
    def queue(
        tracks: T.Tensor((objects + 1, 4), "float32"),
        index: T.Tensor((INDEX,), "int32"),
        features: T.Tensor((4 * (objects + 1), 256), "float32"),
        boxes: T.Tensor((4 * (objects + 1), 11), "float32"),
        past: T.Tensor((3 * (objects + 1), 11), "float32"),
        scores: T.Tensor((objects, 10), "float32"),
        ids: T.Tensor((objects + 1,), "int32"),
        previous: T.Tensor((objects + 1, 4), "float32"),
        x: T.Tensor((objects, 256), "float32"),
        now: T.Tensor((objects, 11), "float32"),
        old_x: T.Tensor((4 * (objects + 1), 256), "float32"),
        old_boxes: T.Tensor((4 * (objects + 1), 11), "float32"),
        side: T.int32,
        selection: T.Tensor((928,), "int32"),
        packed: T.Tensor((901, 256), "float32"),
        positions: T.Tensor((901, 256), "float32"),
        pos: T.Tensor((objects, 256), "float32"),
        ego: T.Tensor((1, 256), "float32"),
        ego_box: T.Tensor((1, 11), "float32"),
        ego_pos: T.Tensor((1, 256), "float32"),
        pose: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            first = T.if_then_else(side == 0, 0, selection[901])
            stop = T.if_then_else(side == 0, selection[901], objects + 1)
            _advance(
                wk,
                workers,
                tracks,
                index,
                features,
                boxes,
                past,
                scores,
                ids,
                previous,
                x,
                now,
                old_x,
                old_boxes,
                first,
                stop,
                pose,
                selection,
                packed,
                positions,
                pos,
                ego,
                ego_box,
                ego_pos,
                objects,
            )

    return queue


def update_queue(workers):
    @T.prim_func
    def queue(
        tracks: T.Tensor((901, 4), "float32"),
        index: T.Tensor((INDEX,), "int32"),
        features: T.Tensor((3604, 256), "float32"),
        boxes: T.Tensor((3604, 11), "float32"),
        past: T.Tensor((2703, 11), "float32"),
        scores: T.Tensor((900, 10), "float32"),
        ids: T.Tensor((901,), "int32"),
        previous: T.Tensor((901, 4), "float32"),
        x: T.Tensor((901, 256), "float32"),
        now: T.Tensor((901, 11), "float32"),
        old_x: T.Tensor((3604, 256), "float32"),
        old_boxes: T.Tensor((3604, 11), "float32"),
        first: T.int32,
        stop: T.int32,
        pose: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            _advance(wk, workers, tracks, index, features, boxes, past, scores, ids, previous, x, now, old_x, old_boxes, first, stop, pose)

    return queue


def encode_past(width, workers):
    @T.prim_func
    def encode(
        out: T.Tensor((2703, 256), "float32"),
        x: T.Tensor((2703, 11), "float32"),
        weight: T.Tensor((4 * width * width,), "float16"),
        params: T.Tensor((12, width), "float32"),
        index: T.Tensor((INDEX,), "int32"),
        start: T.int32,
        size: T.int32,
        column: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.annotate_dma_only(weight)
            w = T.alloc_global((4 * width * width,), "float16", scope="global.vtcm")
            a = T.alloc_shared((64, width), "float16")
            z = T.alloc_shared((64, width), "float16")
            scale = T.alloc_shared((64,), "float32")
            tile = T.alloc_shared((64, width), "float32")
            # The field offset is constant across all rows. Each strip has a
            # static width even for the two fields that share a kernel.
            field = T.view(out, (2703, 256 // width, width))
            T.annotate_layout({a: make_hmx_activation_layout(a), z: make_hmx_output_layout(z)})
            if wk == 0:
                T.dma_copy(weight, w)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(2703, 64 * workers)):
                base = (i * workers + wk) * 64
                if base < index[0]:
                    anchor_input(a, scale, x, base, index[0], 64, width, start, size)
                    for layer in T.serial(4):
                        b = T.make_tensor_from_addr(
                            T.address_of(w[layer * width * width]), (width, width), "float16", storage_scope="shared.dyn"
                        )
                        T.annotate_layout({b: make_hmx_weight_layout(b, True)})
                        T.gemm(a, b, z, transpose_B=True, clear_accum=True)
                        anchor_layer(z, tile, scale, params, 64, width, layer)
                        if layer < 3:
                            T.copy(tile, a)
                    for row in T.serial(T.min(64, index[0] - base)):
                        for col in T.Parallel(width):
                            field[base + row, column // width, col] = tile[row, col]

    return encode


def prepare_slots(workers, *, packed=False, objects=900):
    """One shared value projection, plus the inputs to the three distinct key projections."""

    @T.macro
    def stage(wk, values, keys, history, pos, past, index, weight, bias, boxes=None, fields=None):
        w = T.alloc_global((512 * 256,), "float16", scope="global.vtcm")
        b = T.make_tensor_from_addr(T.address_of(w[0]), (512, 256), "float16", storage_scope="shared.dyn")
        a = T.alloc_shared((32, 256), "float16")
        panel = T.alloc_shared((32, 512), "float32")
        agent = T.alloc_local((1,), "int32")
        T.annotate_layout({a: make_hmx_activation_layout(a), b: make_hmx_weight_layout(b, True)})
        if wk == 0:
            T.dma_copy(weight, w)
        if fields is not None:
            wp, pp, ws, ps, wy, py, wv, pv = fields
            center = T.alloc_global((4 * 128 * 128,), "float16", scope="global.vtcm")
            size = T.alloc_global((4 * 32 * 32,), "float16", scope="global.vtcm")
            yaw = T.alloc_global((4 * 32 * 32,), "float16", scope="global.vtcm")
            vel = T.alloc_global((4 * 64 * 64,), "float16", scope="global.vtcm")
            if wk == 1:
                T.dma_copy(wp, center)
            if wk == 2:
                T.dma_copy(ws, size)
                T.dma_copy(wy, yaw)
            if wk == 3:
                T.dma_copy(wv, vel)
        T.dma_wait()
        T.sync_grid()
        if fields is not None:
            # Each earlier slot contributes one pose, in chronological
            # order. Keep the four fields on chip for the key gather.
            scale = T.alloc_shared((32,), "float32")
            rows = index[0]
            for t in T.serial(T.ceildiv(rows, 32 * workers)):
                start = (t * workers + wk) * 32
                if start < rows:
                    anchor_field(boxes, past, center, pp, scale, start, start, rows, 0, 3, 128, 0)
                    anchor_field(boxes, past, size, ps, scale, start, start, rows, 3, 3, 32, 128)
                    anchor_field(boxes, past, yaw, py, scale, start, start, rows, 6, 2, 32, 160)
                    anchor_field(boxes, past, vel, pv, scale, start, start, rows, 8, 3, 64, 192)
            T.sync_grid()
        for tile in T.serial(T.ceildiv(901, 32 * workers)):
            base = (tile * workers + wk) * 32
            if base < index[2]:
                begin = index[BEGIN + base]
                count = index[BEGIN + T.min(base + 32, index[2])] - begin
                agent[0] = base
                for chunk in T.serial(T.ceildiv(count, 32)):
                    offset = base * 4 + chunk * 32
                    for i in T.serial(32):
                        entry = chunk * 32 + i
                        if entry < count:
                            ix = begin + entry
                            slot = index[SLOT + ix]
                            for j in T.Parallel(256):
                                panel[i, j] = history[slot, j]
                            if base < index[1]:
                                while index[BEGIN + agent[0] + 1] <= ix:
                                    agent[0] += 1
                                if slot % 4 == 3:
                                    for j in T.Parallel(256):
                                        panel[i, 256 + j] = pos[agent[0] if packed else slot // 4, j]
                                else:
                                    for j in T.Parallel(256):
                                        panel[i, 256 + j] = past[ix - agent[0], j]
                        else:
                            for j in T.Parallel(512):
                                panel[i, j] = T.float32(0)
                    T.copy(panel[:, :256], a)
                    if base < index[1]:
                        T.copy(panel, keys[offset : offset + 32, :])
                    T.gemm(a, b, panel, transpose_B=True, clear_accum=True)
                    for i, j in T.Parallel(32, 512):
                        values[offset + i, j] = T.Cast("float16", panel[i, j] + bias[j])

    @T.prim_func
    def prepare(
        values: T.Tensor((PADDED * 4, 512), "float16"),
        keys: T.Tensor((PADDED * 4, 512), "float16"),
        history: T.Tensor((3604, 256), "float32"),
        pos: T.Tensor((901, 256), "float32"),
        past: T.Tensor((2703, 256), "float32"),
        index: T.Tensor((INDEX,), "int32"),
        weight: T.Tensor((512 * 256,), "float16"),
        bias: T.Tensor((512,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.annotate_dma_only(weight)
            stage(wk, values, keys, history, pos, past, index, weight, bias)

    if not packed:
        return prepare

    @T.prim_func
    def slots(
        values: T.Tensor((PADDED * 4, 512), "float16"),
        keys: T.Tensor((PADDED * 4, 512), "float16"),
        history: T.Tensor((4 * (objects + 1), 256), "float32"),
        pos: T.Tensor((901, 256), "float32"),
        boxes: T.Tensor((3 * (objects + 1), 11), "float32"),
        index: T.Tensor((INDEX,), "int32"),
        weight: T.Tensor((512 * 256,), "float16"),
        bias: T.Tensor((512,), "float32"),
        wp: T.Tensor((4 * 128 * 128,), "float16"),
        pp: T.Tensor((12, 128), "float32"),
        ws: T.Tensor((4 * 32 * 32,), "float16"),
        ps: T.Tensor((12, 32), "float32"),
        wy: T.Tensor((4 * 32 * 32,), "float16"),
        py: T.Tensor((12, 32), "float32"),
        wv: T.Tensor((4 * 64 * 64,), "float16"),
        pv: T.Tensor((12, 64), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.annotate_dma_only(weight, wp, ws, wy, wv)
            past = T.alloc_global((3 * (objects + 1), 256), "float32", scope="global.vtcm")
            stage(wk, values, keys, history, pos, past, index, weight, bias, boxes, (wp, pp, ws, ps, wy, py, wv, pv))

    return slots


@T.macro
def short_attention(q, k, v, r, start, count, q10: bool = False):
    """Attend to two, three or four chronological slots in each of eight heads."""
    products = T.alloc_shared((32, 64), "float32")
    score = T.alloc_shared((32,), "float32")
    weights = T.alloc_shared((8, 4), "float32")
    peak = T.alloc_shared((8,), "float32")
    total = T.alloc_shared((8,), "float32")
    for t in T.serial(4):
        if t < count:
            for h, j in T.Parallel(8, 64):
                products[8 * t + h, j] = q[r, 64 * h + j] * k[start + t, 64 * h + j]
        else:
            for h, j in T.Parallel(8, 64):
                products[8 * t + h, j] = T.float32(0)
    T.reduce_sum(products, score, dim=1)
    for h, t in T.Parallel(8, 4):
        weights[h, t] = T.if_then_else(t < count, score[t * 8 + h] * T.float32(0.125), T.float32(-1e30))
    T.reduce_max(weights, peak, dim=1)
    if q10:
        # Eight heads of four slots occupy half a vector of FP16 values.
        # Pad the other half for exp2 and sum the active lanes in float.
        z = T.alloc_shared((64,), "float16")
        for h, t in T.Parallel(8, 4):
            z[4 * h + t] = T.Cast("float16", (weights[h, t] - peak[h]) * T.float32(1.4426950408889634))
        for i in T.Parallel(32):
            z[32 + i] = T.float16(0)
        for i in T.Parallel(64):
            z[i] = T.exp2(z[i])
        for h, t in T.Parallel(8, 4):
            weights[h, t] = T.Cast("float32", z[4 * h + t])
    else:
        for h, t in T.Parallel(8, 4):
            weights[h, t] = T.exp(weights[h, t] - peak[h])
    T.reduce_sum(weights, total, dim=1)
    for h, t in T.Parallel(8, 4):
        weights[h, t] = weights[h, t] / total[h]
    for h in T.serial(8):
        for j in T.Parallel(64):
            q[r, h * 64 + j] = weights[h, 0] * v[start, h * 64 + j]
        for t in T.serial(1, count):
            for j in T.Parallel(64):
                q[r, h * 64 + j] += weights[h, t] * v[start + t, h * 64 + j]


def attend_history(workers, *, packed=False):
    q10 = packed and q10_attention(workers)

    @T.prim_func
    def temporal(
        y: T.Tensor((901, 256), "float32"),
        x: T.Tensor((901, 256), "float32"),
        pos: T.Tensor((901, 256), "float32"),
        values: T.Tensor((PADDED * 4, 512), "float16"),
        keys: T.Tensor((PADDED * 4, 512), "float16"),
        index: T.Tensor((INDEX,), "int32"),
        wq: T.Tensor((512 * 512,), "float16"),
        bq: T.Tensor((512,), "float32"),
        wk: T.Tensor((512 * 512,), "float16"),
        bk: T.Tensor((512,), "float32"),
        wv: T.Tensor((512 * 512,), "float16"),
        bv: T.Tensor((512,), "float32"),
        wo: T.Tensor((512 * 512,), "float16"),
        bo: T.Tensor((512,), "float32"),
        wa: T.Tensor((256 * 512,), "float16"),
        ba: T.Tensor((256,), "float32"),
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": q10, "tl.hexagon_exp2_q10": q10})
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(wq, wk, wv, wo, wa)
            tq = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tk = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tv = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            to = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            ta = T.alloc_global((256 * 512,), "float16", scope="global.vtcm")
            mq = T.make_tensor_from_addr(T.address_of(tq[0]), (512, 512), "float16", storage_scope="shared.dyn")
            mk = T.make_tensor_from_addr(T.address_of(tk[0]), (512, 512), "float16", storage_scope="shared.dyn")
            mv = T.make_tensor_from_addr(T.address_of(tv[0]), (512, 512), "float16", storage_scope="shared.dyn")
            mo = T.make_tensor_from_addr(T.address_of(to[0]), (512, 512), "float16", storage_scope="shared.dyn")
            ma = T.make_tensor_from_addr(T.address_of(ta[0]), (256, 512), "float16", storage_scope="shared.dyn")
            q = T.alloc_shared((32, 512), "float32")
            k = T.alloc_shared((128, 512), "float32")
            v = T.alloc_shared((128, 512), "float32")
            a = T.alloc_shared((32, 512), "float16")
            projected = T.alloc_shared((32, 512), "float32")
            c = T.alloc_shared((32, 256), "float32")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    mq: make_hmx_weight_layout(mq, True),
                    mk: make_hmx_weight_layout(mk, True),
                    mv: make_hmx_weight_layout(mv, True),
                    mo: make_hmx_weight_layout(mo, True),
                    ma: make_hmx_weight_layout(ma, True),
                }
            )
            if worker == 0:
                T.dma_copy(wq, tq)
                T.dma_copy(wa, ta)
            if worker == 1:
                T.dma_copy(wk, tk)
            if worker == 2:
                T.dma_copy(wv, tv)
            if worker == 3:
                T.dma_copy(wo, to)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(901, 32 * workers)):
                base = (i * workers + worker) * 32
                if base < index[2]:
                    rows = T.min(32, index[2] - base)
                    if base < index[1]:
                        T.fill(q, 0)
                        for r in T.serial(rows):
                            row = base + r if packed else index[32 + base + r]
                            for j in T.Parallel(256):
                                q[r, j] = x[row, j]
                                q[r, 256 + j] = pos[row, j]
                        T.copy(q, a)
                        T.gemm(a, mq, q, transpose_B=True, clear_accum=True)
                        for r, j in T.Parallel(32, 512):
                            q[r, j] += bq[j]
                        begin = index[BEGIN + base]
                        count = index[BEGIN + base + rows] - begin
                        for chunk in T.serial(T.ceildiv(count, 32)):
                            offset = base * 4 + chunk * 32
                            T.copy(keys[offset : offset + 32, :], a)
                            T.gemm(a, mk, projected, transpose_B=True, clear_accum=True)
                            for r, j in T.Parallel(32, 512):
                                k[chunk * 32 + r, j] = projected[r, j] + bk[j]
                            T.copy(values[offset : offset + 32, :], a)
                            T.gemm(a, mv, projected, transpose_B=True, clear_accum=True)
                            for r, j in T.Parallel(32, 512):
                                v[chunk * 32 + r, j] = projected[r, j] + bv[j]
                        for r in T.serial(rows):
                            left = index[BEGIN + base + r]
                            length = index[BEGIN + base + r + 1] - left
                            if length > 1:
                                short_attention(q, k, v, r, left - begin, length, q10)
                            else:
                                for j in T.Parallel(512):
                                    q[r, j] = v[left - begin, j]
                    else:
                        # With one key per row the value gets all the weight.
                        T.copy(values[base * 4 : base * 4 + 32, :], a)
                        T.gemm(a, mv, q, transpose_B=True, clear_accum=True)
                        for r, j in T.Parallel(32, 512):
                            q[r, j] += bv[j]
                    T.copy(q, a)
                    T.gemm(a, mo, projected, transpose_B=True, clear_accum=True)
                    for r, j in T.Parallel(32, 512):
                        projected[r, j] += bo[j]
                    for r in T.serial(rows):
                        row = base + r if packed else index[32 + base + r]
                        for j in T.Parallel(256):
                            projected[r, j] += x[row, j]
                            projected[r, 256 + j] += pos[row, j]
                    T.copy(projected, a)
                    T.gemm(a, ma, c, transpose_B=True, clear_accum=True)
                    for r in T.serial(rows):
                        row = base + r if packed else index[32 + base + r]
                        for j in T.Parallel(256):
                            y[row, j] = c[r, j] + ba[j]

    return temporal


def selected_slots(workers):
    return prepare_slots(workers, packed=True)


def selected_history(workers):
    return attend_history(workers, packed=True)


def compact_queue(workers):
    return selected_queue(workers, objects=600)


def compact_slots(workers):
    return prepare_slots(workers, packed=True, objects=600)
