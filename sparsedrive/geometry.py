"""Compose geometry projections and their row operations in local memory."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_output_layout, make_hmx_weight_layout

from .common import anchor_layer, position_scale
from .dense import _camera_inputs


def embed_rows(stride, workers):
    if stride not in (16, 40):
        raise ValueError("Expected cameras or line anchors")

    width = 12 if stride == 16 else 40

    @T.prim_func
    def embed(
        dst: T.Tensor((1,), "float32"),
        src: T.Tensor((1,), "float32"),
        w0: T.Tensor((256 * 128,), "float16"),
        w1: T.Tensor((256 * 256,), "float16"),
        params: T.Tensor((6, 256), "float32"),
        rows: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            x = T.make_tensor_from_addr(src.data, (rows, stride), "float32")
            y = T.make_tensor_from_addr(dst.data, (rows, 256), "float32")
            source = T.alloc_shared((64, 128), "float32")
            values = T.alloc_shared((64, 256), "float32")
            T.annotate_dma_only(w0, w1)
            t0 = T.alloc_global((256 * 128,), "float16", scope="global.vtcm")
            t1 = T.alloc_global((256 * 256,), "float16", scope="global.vtcm")
            b0 = T.make_tensor_from_addr(T.address_of(t0[0]), (256, 128), "float16", storage_scope="shared.dyn")
            b1 = T.make_tensor_from_addr(T.address_of(t1[0]), (256, 256), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((64, 128), "float16")
            scales = T.alloc_shared((64,), "float32")
            z = T.alloc_shared((64, 256), "float16")
            c = T.alloc_shared((64, 256), "float16")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_activation_layout(z),
                    c: make_hmx_output_layout(c),
                    b0: make_hmx_weight_layout(b0, True),
                    b1: make_hmx_weight_layout(b1, True),
                }
            )
            if worker == 0:
                T.dma_copy(w0, t0)
            if worker == 1:
                T.dma_copy(w1, t1)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, workers * 64)):
                base = (i * workers + worker) * 64
                if base < rows:
                    T.clear(source)
                    for r in T.serial(T.min(64, rows - base)):
                        for j in T.serial(width):
                            source[r, j] = x[base + r, j]
                    if stride == 40:
                        peak = T.alloc_shared((64, 1), "float32")
                        T.reduce_absmax(source, peak, dim=1)
                        position_scale(peak, scales, 64, 1)
                        for r in T.serial(64):
                            if scales[r] > T.float32(1):
                                for j in T.Parallel(128):
                                    source[r, j] = source[r, j] / scales[r]
                    T.copy(source, a)
                    T.gemm(a, b0, c, transpose_B=True, clear_accum=True)
                    if stride == 40:
                        anchor_layer(c, values, scales, params, 64, 256, 0)
                    else:
                        anchor_layer(c, values, None, params, 64, 256, 0)
                    T.copy(values, z)
                    T.gemm(z, b1, c, transpose_B=True, clear_accum=True)
                    anchor_layer(c, values, None, params, 64, 256, 1)
                    for r in T.serial(T.min(64, rows - base)):
                        for j in T.Parallel(256):
                            y[base + r, j] = values[r, j]

    return embed


@T.macro
def _features(x, tile, base, rows: int):
    # HMX consumes a complete tile even on the last four boxes or lines.
    m = tile.shape[0]
    if base + m <= rows:
        T.copy(x[base : base + m, :], tile)
    else:
        T.fill(tile, 0)
        if rows % m:
            T.copy(x[rows - rows % m : rows, :], tile[: rows % m, :])


@T.macro
def _box_points(dst, tile, anchor, prior, bias, base):
    # Each box has seven fixed offsets and six learned XYZ offsets.
    learned = T.alloc_shared((32,), "float32")
    for i in T.serial(T.min(tile.shape[0], dst.shape[0] - base)):
        r = base + i
        for k in T.Parallel(32):
            learned[k] = T.sigmoid(tile[i, k] + bias[k]) - T.float32(0.5)
        width = T.exp(anchor[r, 3])
        length = T.exp(anchor[r, 4])
        height = T.exp(anchor[r, 5])
        for j in T.serial(13):
            x = width * T.if_then_else(j < 7, prior[j, 0], learned[(j - 7) * 3])
            y = length * T.if_then_else(j < 7, prior[j, 1], learned[(j - 7) * 3 + 1])
            z = height * T.if_then_else(j < 7, prior[j, 2], learned[(j - 7) * 3 + 2])
            dst[r, j * 3] = anchor[r, 0] + x * anchor[r, 7] - y * anchor[r, 6]
            dst[r, j * 3 + 1] = anchor[r, 1] + x * anchor[r, 6] + y * anchor[r, 7]
            dst[r, j * 3 + 2] = anchor[r, 2] + z


@T.macro
def _line_points(dst, tile, anchor, heights, bias, base, planar: bool):
    # Each of the 20 anchors has three offsets at each of five heights.
    for i in T.serial(T.min(tile.shape[0], anchor.shape[0] - base)):
        for j in T.serial(20):
            for k in T.unroll(15):
                p = j * 15 + k
                # Keep the three stores together so the 15-point loop
                # vectorizes. The sampler reads contiguous coordinate planes.
                if planar:
                    dst[0, (base + i) * 300 + p] = tile[i, 2 * p] + bias[2 * p] + anchor[base + i, 2 * j]
                    dst[1, (base + i) * 300 + p] = tile[i, 2 * p + 1] + bias[2 * p + 1] + anchor[base + i, 2 * j + 1]
                    dst[2, (base + i) * 300 + p] = heights[k // 3]
                else:
                    dst[base + i, 3 * p] = tile[i, 2 * p] + bias[2 * p] + anchor[base + i, 2 * j]
                    dst[base + i, 3 * p + 1] = tile[i, 2 * p + 1] + bias[2 * p + 1] + anchor[base + i, 2 * j + 1]
                    dst[base + i, 3 * p + 2] = heights[k // 3]


def point_projection(rows, workers):
    if rows not in (900, 100):
        raise ValueError("Expected boxes or map lines")
    # Give four workers a tile of lines while preserving row pairs for FP16 packing.
    m = 32 if rows == 100 else 64
    p, n = (13, 64) if rows == 900 else (300, 640)
    width, shape = (11, (7, 3)) if rows == 900 else (40, (5,))

    @T.prim_func
    def points(
        out: T.Tensor((rows, p * 3), "float32"),
        x: T.Tensor((rows, 256), "float32"),
        w: T.Tensor((n * 256,), "float16"),
        bias: T.Tensor((n,), "float32"),
        anchor: T.Tensor((rows, width), "float32"),
        prior: T.Tensor(shape, "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(w)
            panel = T.alloc_global((n * 256,), "float16", scope="global.vtcm")
            b = T.make_tensor_from_addr(T.address_of(panel[0]), (n, 256), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((m, 256), "float16")
            c = T.alloc_shared((m, n), "float32")
            T.annotate_layout({a: make_hmx_activation_layout(a), b: make_hmx_weight_layout(b, True)})
            if worker == 0:
                T.dma_copy(w, panel)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, workers * m)):
                r = (i * workers + worker) * m
                if r < rows:
                    _features(x, a, r, rows)
                    T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                    if rows == 900:
                        _box_points(out, c, anchor, prior, bias, r)
                    else:
                        _line_points(out, c, anchor, prior, bias, r, False)

    return points


def detection_projection(workers):
    """Share the object tile between the point and camera query projections."""

    # With 29 tiles, five of the six workers still have work in the last round.
    m = 32 if workers == 6 else 64

    @T.prim_func
    def project(
        points: T.Tensor((900, 39), "float32"),
        x: T.Tensor((900, 256), "float32"),
        offset: T.Tensor((64 * 256,), "float16"),
        offset_b: T.Tensor((64,), "float32"),
        anchor: T.Tensor((900, 11), "float32"),
        prior: T.Tensor((7, 3), "float32"),
        weight: T.Tensor((416 * 256,), "float16"),
        bias: T.Tensor((416,), "float32"),
        logits: T.Tensor((906, 416), "float32"),
        pos: T.Tensor((900, 256), "float32"),
        cam: T.Tensor((6, 256), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as w:
            T.annotate_dma_only(offset, weight)
            op = T.alloc_global((64 * 256,), "float16", scope="global.vtcm")
            wp = T.alloc_global((416 * 256,), "float16", scope="global.vtcm")
            b = T.make_tensor_from_addr(T.address_of(op[0]), (64, 256), "float16", storage_scope="shared.dyn")
            d = T.make_tensor_from_addr(T.address_of(wp[0]), (416, 256), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((m, 256), "float16")
            q = T.alloc_shared((m, 256), "float16")
            c = T.alloc_shared((m, 64), "float32")
            query = T.alloc_shared((m, 256), "float32")
            z = T.alloc_shared((m, 416), "float32")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    q: make_hmx_activation_layout(q),
                    b: make_hmx_weight_layout(b, True),
                    d: make_hmx_weight_layout(d, True),
                }
            )
            if w == 0:
                T.dma_copy(offset, op)
            if w == 1:
                T.dma_copy(weight, wp)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(906, m * workers)):
                r = (i * workers + w) * m
                if r < 906:
                    _features(x, a, r, 900)
                    # The last tile holds four objects and six camera embeddings.
                    for j in T.serial(m):
                        row = r + j
                        if row < 900:
                            for k in T.Parallel(256):
                                query[j, k] = x[row, k] + pos[row, k]
                        elif row < 906:
                            for k in T.Parallel(256):
                                query[j, k] = cam[row - 900, k]
                        else:
                            for k in T.Parallel(256):
                                query[j, k] = T.float32(0)
                    T.copy(query, q)
                    T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                    _box_points(points, c, anchor, prior, offset_b, r)
                    T.gemm(q, d, z, transpose_B=True, clear_accum=True)
                    for j in T.serial(T.min(m, 906 - r)):
                        for k in T.Parallel(416):
                            logits[r + j, k] = z[j, k] + bias[k]

    return project


@T.macro
def _sampling_projection(worker, xyz, x, offsets, offset_bias, anchor, prior, panels, packed, pos, cam, rows: int):
    # With 64 lines the last tile is camera-only. Boxes reuse the
    # projection weights across tiles. The prepared box panel includes
    # the 32 padding columns needed for full-register stores.
    m = 32
    w = 448 if rows != 100 and rows != 80 and rows != 64 else 960
    a = 64 if rows != 100 and rows != 80 and rows != 64 else 640
    count = 1 if rows != 100 and rows != 80 and rows != 64 else 10
    wp = T.alloc_global((w * 256,), "float16", scope="global.vtcm")
    op = T.alloc_global((a * 256,), "float16", scope="global.vtcm")
    if worker == 0:
        T.dma_copy(panels[0 : w * 256], wp)
    if worker == 1:
        T.dma_copy(offsets, op)
    b = T.make_tensor_from_addr(T.address_of(wp[0]), (w, 256), "float16", storage_scope="shared.dyn")
    d = T.make_tensor_from_addr(T.address_of(op[0]), (a, 256), "float16", storage_scope="shared.dyn")
    q = T.alloc_shared((m, 256), "float16")
    features = T.alloc_shared((m, 256), "float16")
    query = T.alloc_shared((m, 256), "float32")
    result = T.alloc_shared((m, a), "float32")
    c = T.alloc_shared((m, w), "float16")
    h = T.alloc_shared((m, w), "float16")
    T.annotate_layout(
        {
            b: make_hmx_weight_layout(b, True),
            d: make_hmx_weight_layout(d, True),
            q: make_hmx_activation_layout(q),
            features: make_hmx_activation_layout(features),
            c: make_hmx_output_layout(c),
        }
    )
    T.dma_wait()
    T.sync_grid()
    for i in T.serial(T.ceildiv(rows + 6, 4 * m)):
        r = (4 * i + worker) * m
        if r < rows + 6:
            _features(x, features, r, rows)
            _camera_inputs(query, x, pos, cam, r, rows, m)
            T.copy(query, q)
            if r < rows:
                T.gemm(features, d, result, transpose_B=True, clear_accum=True)
                if rows == 100 or rows == 80 or rows == 64:
                    _line_points(xyz, result, anchor, prior, offset_bias, r, True)
                else:
                    _box_points(xyz, result, anchor, prior, offset_bias, r)
        for j in T.serial(count):
            if j > 0:
                if worker == 0:
                    T.dma_copy(panels[j * w * 256 : (j + 1) * w * 256], wp)
                T.dma_wait()
                T.sync_grid()
            if r < rows + 6:
                T.gemm(q, b, c, transpose_B=True, clear_accum=True)
                T.copy(c, h)
                for k in T.serial(T.min(m, rows + 6 - r)):
                    # Store raw HMX results in the factor buffer. Put the
                    # cameras first so each row can be normalized in place.
                    row = T.if_then_else(r + k < rows, r + k + 6, r + k - rows)
                    for col in T.Parallel(w):
                        packed[row, j * w + col] = h[k, col]
            if rows == 100 or rows == 80 or rows == 64:
                T.sync_grid()
    if rows != 100 and rows != 80 and rows != 64:
        T.sync_grid()
