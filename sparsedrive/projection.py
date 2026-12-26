"""Row kernels shared by perception, motion and decoding."""

from pathlib import Path

from tilelang.hexagon import language as T

from .common import normalize, top

SOURCE = Path(__file__).with_name("center.h").read_text()


@T.macro
def warp_box(dst, row, src, old, pose, elapsed):
    """Move the center, heading and velocity into the current ego frame."""
    for j in T.serial(3):
        p = 4 * j
        v = pose[p] * src[old, 8] + pose[p + 1] * src[old, 9] + pose[p + 2] * src[old, 10]
        x = pose[p] * (src[old, 0] + elapsed * src[old, 8])
        y = pose[p + 1] * (src[old, 1] + elapsed * src[old, 9])
        z = pose[p + 2] * (src[old, 2] + elapsed * src[old, 10])
        dst[row, j] = x + y + z + pose[p + 3]
        dst[row, j + 3] = src[old, j + 3]
        dst[row, j + 8] = v
        if j < 2:
            dst[row, 7 - j] = pose[p] * src[old, 7] + pose[p + 1] * src[old, 6]


@T.macro
def _select(dst, a, b, c, rows, width, keep, temporal):
    # The heap follows scalar indices. Keep both arrays in the worker cache.
    scores = T.alloc_local((900,), "float32")
    order = T.alloc_local((900,), "int32")
    indices = T.make_tensor_from_addr(dst.data, (keep,), "int32")
    rank = T.make_tensor_from_addr(dst.data, (keep + rows,), "float32")
    logits = T.make_tensor_from_addr(a.data, (rows, width), "float32")
    previous = T.make_tensor_from_addr(b.data, (keep,), "float32")
    pose = T.make_tensor_from_addr(c.data, (32,), "float32")
    for i in T.serial(rows):
        scores[i] = logits[i, 0]
        for j in T.serial(1, width):
            scores[i] = T.max(scores[i], logits[i, j])
        if temporal:
            scores[i] = T.sigmoid(scores[i])
            if i < keep and pose[18] != 0:
                scores[i] = T.max(scores[i], previous[i] * T.float32(0.6))
            rank[keep + i] = scores[i]
    top(scores, order, indices, rows, keep)


@T.macro
def _assign_ids(dst, a, b, rows, keep):
    old = T.make_tensor_from_addr(a.data, (2 * keep + 1,), "int32")
    ids = T.make_tensor_from_addr(dst.data, (rows + 1,), "int32")
    pose = T.make_tensor_from_addr(b.data, (32,), "float32")
    begin = T.if_then_else(pose[18] != 0, keep, 0)
    first = T.if_then_else(pose[19] != 0, old[2 * keep], 0)
    for i in T.serial(begin):
        ids[i] = old[keep + i]
    for i in T.serial(begin, rows + 1):
        ids[i] = first + (i - begin)


@T.macro
def _copy_row(out, src, r, index, n):
    if n == 256:
        vectors = T.make_tensor_from_addr(out.data, (out.shape[0], 256), "float32")
        features = T.make_tensor_from_addr(src.data, (src.shape[0], 256), "float32")
        for j in T.Parallel(256):
            vectors[r, j] = features[index, j]
    else:
        for j in T.serial(n):
            out[r, j] = src[index, j]


@T.macro
def _normalize_row(out, src, gain, bias, r, width: int):
    dst = T.make_tensor_from_addr(out.data, (out.shape[0], width), "float32")
    x = T.make_tensor_from_addr(src.data, (src.shape[0], width), "float32")
    tile = T.alloc_shared((1, width), "float32")
    for j in T.Parallel(width):
        tile[0, j] = x[r, j]
    normalize(tile, gain, bias, 1, width)
    for j in T.Parallel(width):
        dst[r, j] = tile[0, j]


@T.macro
def _norm(out, src, b, c, r, n):
    gain = T.make_tensor_from_addr(b.data, (n,), "float32")
    bias = T.make_tensor_from_addr(c.data, (n,), "float32")
    if n == 256:
        _normalize_row(out, src, gain, bias, r, 256)
    elif n == 512:
        _normalize_row(out, src, gain, bias, r, 512)
    else:
        total = T.alloc_local((1,), "float32")
        total[0] = T.float32(0)
        for j in T.serial(n):
            total[0] += src[r, j]
        mean = total[0] / T.Cast("float32", n)
        total[0] = T.float32(0)
        for j in T.serial(n):
            delta = src[r, j] - mean
            total[0] += delta * delta
        scale = T.rsqrt(total[0] / T.Cast("float32", n) + T.float32(1e-5))
        for j in T.serial(n):
            out[r, j] = (src[r, j] - mean) * scale * gain[j] + bias[j]


@T.macro
def _add(y, a, b, r, rows, width: int):
    dst = T.make_tensor_from_addr(y.data, (rows, width), "float32")
    lhs = T.make_tensor_from_addr(a.data, (rows, width), "float32")
    rhs = T.make_tensor_from_addr(b.data, (rows, width), "float32")
    for j in T.Parallel(width):
        dst[r, j] = lhs[r, j] + rhs[r, j]


def rows_kernel(workers):
    @T.prim_func
    def transform(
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
            if action[0] == 4:
                if worker == 0:
                    _select(y, a, b, c, rows, n, k, start != 0)
            elif action[0] == 7:
                if worker == 0:
                    _assign_ids(y, a, b, rows, k)
            else:
                width = T.max(1, n)
                dst = T.make_tensor_from_addr(y.data, (rows, width), "float32")
                src = T.make_tensor_from_addr(a.data, (T.max(900, rows), width), "float32")
                other = T.make_tensor_from_addr(b.data, (rows, width), "float32")
                index = T.make_tensor_from_addr(c.data, (rows,), "int32")
                for tile in T.serial(T.ceildiv(count, workers)):
                    r = start + worker + tile * workers
                    if r < start + count:
                        if action[0] == 0:
                            _norm(dst, src, b, c, r, n)
                        if action[0] == 1:
                            if n == 256:
                                _add(y, a, b, r, rows, 256)
                            elif n == 512:
                                _add(y, a, b, r, rows, 512)
                            else:
                                for j in T.serial(n):
                                    dst[r, j] = src[r, j] + other[r, j]
                        if action[0] == 2:
                            gain = T.make_tensor_from_addr(c.data, (n,), "float32")
                            for j in T.serial(n):
                                dst[r, j] = src[r, j] + other[r, j] * gain[j]
                        if action[0] == 3:
                            pose = T.make_tensor_from_addr(b.data, (32,), "float32")
                            if n == 40:
                                for j in T.unroll(20):
                                    x = src[r, 2 * j]
                                    y0 = src[r, 2 * j + 1]
                                    dst[r, 2 * j] = pose[0] * x + pose[1] * y0 + pose[3]
                                    dst[r, 2 * j + 1] = pose[4] * x + pose[5] * y0 + pose[7]
                            else:
                                warp_box(dst, r, src, r, pose, pose[16])
                        if action[0] == 5:
                            state = T.make_tensor_from_addr(d.data, (32,), "float32")
                            if state[18] == 0:
                                _copy_row(dst, src, r, r, n)
                            elif r < k:
                                _copy_row(dst, other, r, r, n)
                            else:
                                _copy_row(dst, src, r, index[r - k], n)
                        if action[0] == 6:
                            if n > 0:
                                _copy_row(dst, src, r, index[r], n)
                            else:
                                rank = T.make_tensor_from_addr(c.data, (k + 900,), "float32")
                                dst[r, 0] = rank[k + index[r]]
                                if rows == 600:
                                    ids = T.make_tensor_from_addr(a.data, (901,), "int32")
                                    tracks = T.make_tensor_from_addr(y.data, (1201,), "int32")
                                    tracks[rows + r] = ids[index[r]]
                                    if r == 0:
                                        tracks[2 * rows] = ids[900]

    return transform


def _decode_kernel(workers, custom):
    """Row operations on resident buffers. The scheduler supplies compact lengths."""
    src = SOURCE + Path(__file__).with_name("heads.h").read_text() + Path(__file__).with_name("perception.h").read_text()
    label = "sd_rows"
    if custom:
        label, extra = custom
        src += extra

    @T.prim_func
    def transform(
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
            T.import_source(src)
            T.evaluate(
                T.call_extern(
                    "void",
                    label,
                    y.access_ptr("w"),
                    a.access_ptr("r"),
                    b.access_ptr("r"),
                    c.access_ptr("r"),
                    d.access_ptr("r"),
                    e.access_ptr("r"),
                    op,
                    rows,
                    n,
                    k,
                    start,
                    count,
                    worker,
                    workers,
                )
            )

    return transform
