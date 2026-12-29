"""Projections with prepacked, read-only weight tiles shared by all workers."""

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.env import current_environment
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout, make_hmx_activation_layout, make_hmx_output_layout

from .common import anchor_input, anchor_layer, normalize


def tiles(weight):
    n, k = weight.shape
    if n % 32 or k % 32 or weight.dtype != np.float16:
        raise ValueError("Expected half precision tiles")
    return np.ascontiguousarray(weight.reshape(n // 32, 32, k // 32, 16, 2).transpose(0, 2, 3, 1, 4)).reshape(n, k)


@T.macro
def _camera_inputs(values, x, pos, cam, base, queries: int, m: int):
    for i, j in T.Parallel(m, 256):
        row = base + i
        if row < queries:
            values[i, j] = x[row, j] + pos[row, j]
        elif row < queries + 6:
            values[i, j] = cam[row - queries, j]
        else:
            values[i, j] = T.float32(0)


def camera_projection(queries, workers):
    if queries not in (900, 100):
        raise ValueError("Expected box or line queries")
    return dense(256, 416 if queries == 900 else 9600, workers, queries=queries)


def dense(k, n, workers, *, queries=0):
    m = 64
    width = 960 if n == 9600 else n
    if k % 32 or n % 32 or k * width > 1024 * 512:
        raise ValueError("Unsupported weight panel")

    if queries and (k != 256 or (queries, n) not in ((900, 416), (100, 9600))):
        raise ValueError("Invalid camera projection shape")
    reuse = queries and width < n and queries + 6 <= m * workers

    @T.macro
    def run(x, w, bias, y, rows, pos, cam):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.annotate_dma_only(w)
            panel = T.alloc_global((width * k,), "float16", scope="global.vtcm")
            b = T.make_tensor_from_addr(T.address_of(panel[0]), (width, k), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((m, k), "float16")
            c = T.alloc_shared((m, width), "float16")
            T.annotate_layout({a: make_hmx_activation_layout(a), b: make_hmx_weight_layout(b, True), c: make_hmx_output_layout(c)})
            if not queries:
                inputs = T.make_tensor_from_addr(x.data, (rows, k))
            outputs = T.make_tensor_from_addr(y.data, (rows, n))
            values = T.alloc_shared((m, k), "float32")
            result = T.alloc_shared((m, width), "float32")
            # All map inputs fit in one tile per worker. Keep them across weight panels.
            if reuse:  # noqa: SIM102 - compile-time specialization before the worker guard
                if wk * m < rows:
                    _camera_inputs(values, x, pos, cam, wk * m, queries, m)
                    T.copy(values, a)
            for j in T.serial(n // width):
                if wk == 0:
                    T.dma_copy(w[j * width * k : (j + 1) * width * k], panel)
                T.dma_wait()
                T.sync_grid()
                for i in T.serial(T.ceildiv(rows, m * workers)):
                    base = (i * workers + wk) * m
                    if base < rows:
                        if not reuse:
                            if queries:
                                _camera_inputs(values, x, pos, cam, base, queries, m)
                            else:
                                for r, col in T.Parallel(m, k):
                                    values[r, col] = T.if_then_else(base + r < rows, inputs[base + r, col], T.float32(0))
                            T.copy(values, a)
                        T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                        T.copy(c, result)
                        for r in T.serial(m):
                            if base + r < rows:
                                for col in T.Parallel(width):
                                    outputs[base + r, j * width + col] = result[r, col] + bias[j * width + col]
                if width < n:
                    T.sync_grid()

    if queries:

        @T.prim_func
        def combined(
            x: T.Tensor((queries, 256), "float32"),
            w: T.Tensor((n * k,), "float16"),
            bias: T.Tensor((n,), "float32"),
            y: T.Tensor((queries + 6, n), "float32"),
            pos: T.Tensor((queries, 256), "float32"),
            cam: T.Tensor((6, 256), "float32"),
        ):
            run(x, w, bias, y, queries + 6, pos, cam)

        return combined

    @T.prim_func
    def packed(
        x: T.Tensor((1,), "float32"),
        w: T.Tensor((n * k,), "float16"),
        bias: T.Tensor((n,), "float32"),
        y: T.Tensor((1,), "float32"),
        rows: T.int32,
    ):
        run(x, w, bias, y, rows, x, x)

    return packed


def feed_forward_stage(k, workers, *, finish=None, m=64):
    """Process the FFN stripes, optionally continuing with regression in the same tile."""
    h = 2 * k
    # A separate ReLU lets v73 add the bias directly in the HMX tiles.
    # Rounding to fp16 preserves the order of finite values around zero.
    tiled_relu = finish is not None and current_environment().get("HEXAGON_DSP_ARCH") == "v73"

    @T.macro
    def stage(
        bx,
        first,
        y,
        x,
        res,
        gamma,
        beta,
        hidden,
        bias,
        output,
        out_bias,
        identity,
        id_bias,
        post_g,
        post_b,
        rows,
        proj,
        proj_b,
        weights=None,
        shared=None,
        last=None,
        heads=None,
        embed=None,
        encoder=None,
        args=None,
    ):
        if k == 512:
            wp = T.alloc_global((256 * 256,), "float16", scope="global.vtcm")
            bp = T.make_tensor_from_addr(T.address_of(wp[0]), (256, 256), "float16", storage_scope="shared.dyn")
            sampled = T.alloc_shared((m, 256), "float16")
            T.annotate_layout({bp: make_hmx_weight_layout(bp, True), sampled: make_hmx_activation_layout(sampled)})
            if bx == 3:
                T.dma_copy(proj, wp)
        w0 = T.alloc_global((k * h,), "float16", scope="global.vtcm")
        w1 = T.alloc_global((h * 256,), "float16", scope="global.vtcm")
        w2 = T.alloc_global((k * 256,), "float16", scope="global.vtcm")
        b0 = T.make_tensor_from_addr(T.address_of(w0[0]), (h, k), "float16", storage_scope="shared.dyn")
        b1 = T.make_tensor_from_addr(T.address_of(w1[0]), (256, h), "float16", storage_scope="shared.dyn")
        b2 = T.make_tensor_from_addr(T.address_of(w2[0]), (256, k), "float16", storage_scope="shared.dyn")
        a = T.alloc_shared((m, k), "float16")
        z = T.alloc_shared((m, h), "float16")
        c = T.alloc_shared((m, 256), "float16")
        skip = T.alloc_shared((m, 256), "float16")
        T.annotate_layout(
            {
                b0: make_hmx_weight_layout(b0, True),
                b1: make_hmx_weight_layout(b1, True),
                b2: make_hmx_weight_layout(b2, True),
                a: make_hmx_activation_layout(a),
                z: make_hmx_activation_layout(z),
                c: make_hmx_output_layout(c),
                skip: make_hmx_output_layout(skip),
            }
        )
        if bx == 0:
            T.dma_copy(hidden, w0)
        if bx == 1:
            T.dma_copy(output, w1)
        if bx == 2:
            T.dma_copy(identity, w2)
        T.dma_wait()
        T.sync_grid()
        if finish is not None:
            # Load the refinement and position weights while the workers
            # process their first stripe. Every worker joins, including
            # workers without any rows in the small map head.
            if bx == 0:
                T.dma_copy(weights, shared)
            if bx == 1:
                T.dma_copy(last, heads)
            if bx == 2:
                T.dma_copy(embed, encoder)
        inputs = T.make_tensor_from_addr(x.data, (rows, 256))
        residual = T.make_tensor_from_addr(res.data, (rows, 256))
        outputs = T.make_tensor_from_addr(y.data, (rows, 256))
        values = T.alloc_shared((m, k), "float32")
        # Process hidden channels in panels so six workers and the next
        # box weights fit in VTCM at the same time.
        activated = T.alloc_shared((m, 128), "float32")
        main = T.alloc_shared((m, 256), "float32")
        bypass = T.alloc_shared((m, 256), "float32")
        for i in T.serial(T.ceildiv(rows - first, m * workers)):
            base = first + (i * workers + bx) * m
            if base < rows:
                if finish is not None:
                    if base + m <= rows:
                        T.copy(inputs[base : base + m, :], sampled)
                    else:
                        T.clear(sampled)
                        T.copy(inputs[rows - rows % m : rows, :], sampled[: rows % m, :])
                else:
                    for r, j in T.Parallel(m, 256):
                        values[r, j] = T.if_then_else(base + r < rows, inputs[base + r, j], T.float32(0))
                if k == 512:
                    if finish is None:
                        T.copy(values[:, :256], sampled)
                    T.gemm(sampled, bp, c, transpose_B=True, clear_accum=True)
                    T.copy(c, values[:, :256])
                    if finish is not None:
                        if base + m > rows:
                            T.clear(values[:, 256:])
                        for r in T.serial(T.min(m, rows - base)):
                            for j in T.Parallel(256):
                                values[r, j] = values[r, j] + proj_b[j]
                                values[r, j + 256] = residual[base + r, j]
                    else:
                        for r, j in T.Parallel(m, 256):
                            values[r, j] = values[r, j] + proj_b[j]
                            values[r, j + 256] = T.if_then_else(base + r < rows, residual[base + r, j], T.float32(0))
                normalize(values, gamma, beta, m, k)
                T.copy(values, a)
                T.gemm(a, b0, z, transpose_B=True, clear_accum=True)
                for panel in T.serial(h // 128):
                    start = panel * 128
                    T.copy(z[:, start : start + 128], activated)
                    for r, j in T.Parallel(m, 128):
                        if tiled_relu:
                            activated[r, j] = activated[r, j] + bias[start + j]
                        else:
                            activated[r, j] = T.max(activated[r, j] + bias[start + j], T.float32(0))
                    T.copy(activated, z[:, start : start + 128])
                if tiled_relu:
                    for r, j in T.Parallel(m, h):
                        z[r, j] = T.max(z[r, j], T.float16(0))
                if finish is not None:
                    # Widen the FP16 products directly into the scratch
                    # used for the residual addition and normalization.
                    T.gemm(a, b2, bypass, transpose_B=True, clear_accum=True)
                    T.gemm(z, b1, main, transpose_B=True, clear_accum=True)
                else:
                    T.gemm(a, b2, skip, transpose_B=True, clear_accum=True)
                    T.gemm(z, b1, c, transpose_B=True, clear_accum=True)
                    T.copy(c, main)
                    T.copy(skip, bypass)
                for r, j in T.Parallel(m, 256):
                    main[r, j] = (main[r, j] + out_bias[j]) + (bypass[r, j] + id_bias[j])
                normalize(main, post_g, post_b, m, 256)
                if finish is not None:
                    for r in T.serial(T.min(m, rows - base)):
                        for j in T.Parallel(256):
                            outputs[base + r, j] = main[r, j]
                else:
                    for r, j in T.Parallel(m, 256):
                        if base + r < rows:
                            outputs[base + r, j] = main[r, j]
            if finish is not None:
                if i == 0:
                    T.dma_wait()
                    T.sync_grid()
                if base < rows:
                    finish(main, base, sampled, bypass, args)

    return stage


def feed_forward(k, workers):
    """Project the aggregate if present, normalize, then apply the MLP and skip branch."""
    if k not in (256, 512):
        raise ValueError("Expected a sparse head FFN")
    h = 2 * k

    stage = feed_forward_stage(k, workers)
    if k == 512:

        @T.prim_func
        def projected(
            y: T.Tensor((1,), "float32"),
            x: T.Tensor((1,), "float32"),
            res: T.Tensor((1,), "float32"),
            gamma: T.Tensor((k,), "float32"),
            beta: T.Tensor((k,), "float32"),
            hidden: T.Tensor((k * h,), "float16"),
            bias: T.Tensor((h,), "float32"),
            output: T.Tensor((h * 256,), "float16"),
            out_bias: T.Tensor((256,), "float32"),
            identity: T.Tensor((k * 256,), "float16"),
            id_bias: T.Tensor((256,), "float32"),
            post_g: T.Tensor((256,), "float32"),
            post_b: T.Tensor((256,), "float32"),
            rows: T.int32,
            proj: T.Tensor((256 * 256,), "float16"),
            proj_b: T.Tensor((256,), "float32"),
        ):
            with T.Kernel(workers, num_workers=workers) as bx:
                T.annotate_dma_only(hidden, output, identity, proj)
                stage(bx, 0, y, x, res, gamma, beta, hidden, bias, output, out_bias, identity, id_bias, post_g, post_b, rows, proj, proj_b)

        return projected

    @T.prim_func
    def block(
        y: T.Tensor((1,), "float32"),
        x: T.Tensor((1,), "float32"),
        gamma: T.Tensor((k,), "float32"),
        beta: T.Tensor((k,), "float32"),
        hidden: T.Tensor((k * h,), "float16"),
        bias: T.Tensor((h,), "float32"),
        output: T.Tensor((h * 256,), "float16"),
        out_bias: T.Tensor((256,), "float32"),
        identity: T.Tensor((k * 256,), "float16"),
        id_bias: T.Tensor((256,), "float32"),
        post_g: T.Tensor((256,), "float32"),
        post_b: T.Tensor((256,), "float32"),
        first: T.int32,
        rows: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as bx:
            T.annotate_dma_only(hidden, output, identity)
            stage(
                bx, first, y, x, x, gamma, beta, hidden, bias, output, out_bias, identity, id_bias, post_g, post_b, rows, identity, id_bias
            )

    return block


@T.macro
def anchor_field(x, out, w, params, scale, src_base, base, rows, start, size, width, offset):
    m = 32
    a = T.alloc_shared((m, width), "float16")
    z = T.alloc_shared((m, width), "float16")
    T.annotate_layout({a: make_hmx_activation_layout(a), z: make_hmx_output_layout(z)})
    values = T.alloc_shared((m, width), "float32")
    anchor_input(a, scale, x, src_base, rows, m, width, start, size, skip_unit_scale=True)
    for layer in T.serial(4):
        b = T.make_tensor_from_addr(T.address_of(w[layer * width * width]), (width, width), "float16", storage_scope="shared.dyn")
        T.annotate_layout({b: make_hmx_weight_layout(b, True)})
        T.gemm(a, b, z, transpose_B=True, clear_accum=True)
        anchor_layer(z, values, scale, params, m, width, layer)
        if layer == 3:
            for r, j in T.Parallel(m, width):
                if base + r < rows:
                    out[base + r, offset + j] = values[r, j]
        else:
            T.copy(values, a)


def anchor_embedding(workers):
    """Encode center, size, orientation and velocity for the same rows in one launch."""
    if workers not in (4, 6):
        raise ValueError("Expected four or six workers")
    m = 32

    @T.prim_func
    def embed(
        out: T.Tensor((1,), "float32"),
        x: T.Tensor((1,), "float32"),
        wp: T.Tensor((4 * 128 * 128,), "float16"),
        pp: T.Tensor((12, 128), "float32"),
        ws: T.Tensor((4 * 32 * 32,), "float16"),
        ps: T.Tensor((12, 32), "float32"),
        wy: T.Tensor((4 * 32 * 32,), "float16"),
        py: T.Tensor((12, 32), "float32"),
        wv: T.Tensor((4 * 64 * 64,), "float16"),
        pv: T.Tensor((12, 64), "float32"),
        rows: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            boxes = T.make_tensor_from_addr(x.data, (rows, 11))
            features = T.make_tensor_from_addr(out.data, (rows, 256))
            T.annotate_dma_only(wp, ws, wy, wv)
            pos = T.alloc_global((4 * 128 * 128,), "float16", scope="global.vtcm")
            size = T.alloc_global((4 * 32 * 32,), "float16", scope="global.vtcm")
            yaw = T.alloc_global((4 * 32 * 32,), "float16", scope="global.vtcm")
            vel = T.alloc_global((4 * 64 * 64,), "float16", scope="global.vtcm")
            scale = T.alloc_shared((m,), "float32")
            # Share the four independent transfers and one barrier across all fields.
            if wk == 0:
                T.dma_copy(wp, pos)
            if wk == 1:
                T.dma_copy(ws, size)
            if wk == 2:
                T.dma_copy(wy, yaw)
            if wk == 3:
                T.dma_copy(wv, vel)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, m * workers)):
                base = (i * workers + wk) * m
                if base < rows:
                    # Input fields occupy 3, 3, 2 and 3 floats in each box.
                    # Store directly into the disjoint channel ranges of the embedding.
                    anchor_field(boxes, features, pos, pp, scale, base, base, rows, 0, 3, 128, 0)
                    anchor_field(boxes, features, size, ps, scale, base, base, rows, 3, 3, 32, 128)
                    anchor_field(boxes, features, yaw, py, scale, base, base, rows, 6, 2, 32, 160)
                    anchor_field(boxes, features, vel, pv, scale, base, base, rows, 8, 3, 64, 192)

    return embed
