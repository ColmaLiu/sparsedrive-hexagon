"""Stable third-update selection for the dual detection schedule."""

from tilelang.hexagon import language as T

from .common import top


# Reuse the two unused quality channels of the third update. The first 600
# entries are original row IDs. The inverse also masks padded attention keys.
INVERSE = 608
SLOTS = 1800


@T.macro
def compact_objects(worker, scores, features, anchors, positions, y, out, dst, slots):
    selected = T.alloc_global((600,), "int32", scope="global.vtcm")
    T.sync_grid()
    if worker == 0:
        values = T.alloc_local((900,), "float32")
        order = T.alloc_local((900,), "int32")
        chosen = T.alloc_local((600,), "int32")
        for i in T.serial(900):
            values[i] = scores[i, 0]
            for j in T.unroll(1, 10):
                values[i] = T.max(values[i], scores[i, j])
        # Select by raw class logit before sigmoid and quality. The stable
        # heap breaks ties by original index. Restore slot order after top-k.
        top(values, order, chosen, 900, 600)
        T.clear(order)
        for i in T.serial(600):
            order[chosen[i]] = 1
        count = T.alloc_local((1,), "int32")
        count[0] = 0
        for i in T.serial(900):
            if i == 384:
                slots[600] = T.Cast("float32", count[0])
            slots[INVERSE + i] = T.float32(-1)
            if order[i] != 0:
                selected[count[0]] = i
                slots[count[0]] = T.Cast("float32", i)
                slots[INVERSE + i] = T.Cast("float32", count[0])
                count[0] += 1
        for i in T.serial(900, 960):
            slots[INVERSE + i] = T.float32(-1)
    T.sync_grid()
    for i in T.serial(150):
        r = worker * 150 + i
        src = selected[r]
        for j in T.Parallel(256):
            y[r, j] = features[src, j]
            dst[r, j] = positions[src, j]
        for j in T.serial(11):
            out[r, j] = anchors[src, j]


def restore_objects(workers):
    """Restore original indices for motion queues, IDs and collision checking.

    Only live rows can enter a ranking. Erase the unreachable current slot of
    each dropped track. The other three slots still follow its previous ID.
    """

    @T.prim_func
    def restore(
        y: T.Tensor((900, 256), "float32"),
        boxes: T.Tensor((900, 11), "float32"),
        scores: T.Tensor((900, 10), "float32"),
        quality: T.Tensor((900, 2), "float32"),
        pos: T.Tensor((900, 256), "float32"),
        features: T.Tensor((600, 256), "float32"),
        anchors: T.Tensor((600, 11), "float32"),
        logits: T.Tensor((600, 10), "float32"),
        weights: T.Tensor((600, 2), "float32"),
        positions: T.Tensor((600, 256), "float32"),
        slots: T.Tensor((SLOTS,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as w:
            for i in T.serial(225):
                r = w * 225 + i
                src = T.Cast("int32", slots[INVERSE + r])
                if src >= 0:
                    for j in T.Parallel(256):
                        y[r, j] = features[src, j]
                        pos[r, j] = positions[src, j]
                    for j in T.serial(11):
                        boxes[r, j] = anchors[src, j]
                    for j in T.serial(10):
                        scores[r, j] = logits[src, j]
                    for j in T.serial(2):
                        quality[r, j] = weights[src, j]
                else:
                    for j in T.Parallel(256):
                        y[r, j] = T.float32(0)
                        pos[r, j] = T.float32(0)
                    for j in T.serial(11):
                        boxes[r, j] = T.float32(0)
                    for j in T.serial(10):
                        scores[r, j] = T.float32(-4096)
                    for j in T.serial(2):
                        quality[r, j] = T.float32(0)

    return restore
