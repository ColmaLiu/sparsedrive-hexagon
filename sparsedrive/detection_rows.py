"""Stable third-update selection for the dual detection schedule."""

from tilelang.hexagon import language as T

from .common import top


# Reuse the two unused quality channels of the third update. The first 600
# entries are original row IDs. Entry 600 counts the history prefix.
SLOTS = 608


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
            if order[i] != 0:
                selected[count[0]] = i
                slots[count[0]] = T.Cast("float32", i)
                count[0] += 1
    T.sync_grid()
    for i in T.serial(150):
        r = worker * 150 + i
        src = selected[r]
        for j in T.Parallel(256):
            y[r, j] = features[src, j]
            dst[r, j] = positions[src, j]
        for j in T.serial(11):
            out[r, j] = anchors[src, j]
