"""Project the selected objects or lanes once and keep all eight heads in VTCM."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_output_layout, make_hmx_weight_layout

from .common import masked_softmax, normalize, q10_attention
from .motion_history import INDEX


@T.macro
def _input(tile, x, pos, base, stop, rows: int, width: int):
    if width == 512:
        # Object queries concatenate features and positions.
        if base + rows <= stop:
            T.copy(x[base : base + rows, :], tile[:, :256])
            T.copy(pos[base : base + rows, :], tile[:, 256:])
        else:
            T.fill(tile, 0)
            T.copy(x[base:stop, :], tile[: stop - base, :256])
            T.copy(pos[base:stop, :], tile[: stop - base, 256:])
    else:
        features = T.alloc_shared((rows, 256), "float32")
        for i in T.serial(rows):
            for j in T.Parallel(256):
                features[i, j] = T.if_then_else(base + i < stop, x[base + i, j] + pos[base + i, j], T.float32(0))
        T.copy(features, tile)


@T.macro
def _heads(storage, projected, bias, depth: int, key: bool):
    # Each head is one contiguous matrix in the operand layout for its product.
    panel = T.alloc_shared((depth, depth), "float32")
    for h in T.serial(8):
        for i, j in T.Parallel(depth, depth):
            panel[i, j] = projected[i, h * depth + j] + bias[h * depth + j]
        dst = T.make_tensor_from_addr(T.address_of(storage[h * depth * depth]), (depth, depth), "float16", storage_scope="shared.dyn")
        T.annotate_layout({dst: make_hmx_weight_layout(dst, key)})
        T.copy(panel, dst)


def small_attention(objects, workers, *, selected=False):
    q10 = selected and q10_attention(workers)
    limit_type = T.Tensor((INDEX,), "int32") if selected else T.int32
    d, rows = (64, 51) if objects else (32, 10)
    n = 8 * d

    @T.prim_func
    def attend(
        y: T.Tensor((901, 256), "float32"),
        x: T.Tensor((901, 256), "float32"),
        pos: T.Tensor((901, 256), "float32"),
        key: T.Tensor((rows, 256), "float32"),
        kp: T.Tensor((rows, 256), "float32"),
        wq: T.Tensor((n * n,), "float16"),
        bq: T.Tensor((n,), "float32"),
        wk: T.Tensor((n * n,), "float16"),
        bk: T.Tensor((n,), "float32"),
        wv: T.Tensor((n * n,), "float16"),
        bv: T.Tensor((n,), "float32"),
        wo: T.Tensor((n * n,), "float16"),
        bo: T.Tensor((n,), "float32"),
        wp: T.Tensor((n * 256,), "float16"),
        bp: T.Tensor((n,), "float32"),
        wa: T.Tensor((256 * n,), "float16"),
        ba: T.Tensor((256,), "float32"),
        g: T.Tensor((256,), "float32"),
        b: T.Tensor((256,), "float32"),
        first: T.int32,
        limit: limit_type,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": q10, "tl.hexagon_exp2_q10": q10})
        with T.Kernel(workers, num_workers=workers) as worker:
            stop = limit[2] if selected else limit
            T.annotate_dma_only(wq, wk, wv, wo, wp, wa)
            tq = T.alloc_global((n * n,), "float16", scope="global.vtcm")
            tk = T.alloc_global((n * n,), "float16", scope="global.vtcm")
            tv = T.alloc_global((n * n,), "float16", scope="global.vtcm")
            to = T.alloc_global((n * n,), "float16", scope="global.vtcm")
            tp = T.alloc_global((n * 256,), "float16", scope="global.vtcm")
            ta = T.alloc_global((256 * n,), "float16", scope="global.vtcm")
            mq = T.make_tensor_from_addr(T.address_of(tq[0]), (n, n), "float16", storage_scope="shared.dyn")
            mk = T.make_tensor_from_addr(T.address_of(tk[0]), (n, n), "float16", storage_scope="shared.dyn")
            mv = T.make_tensor_from_addr(T.address_of(tv[0]), (n, n), "float16", storage_scope="shared.dyn")
            mo = T.make_tensor_from_addr(T.address_of(to[0]), (n, n), "float16", storage_scope="shared.dyn")
            keys = T.alloc_global((8 * d * d,), "float16", scope="global.vtcm")
            values = T.alloc_global((8 * d * d,), "float16", scope="global.vtcm")
            k = T.alloc_shared((d, n), "float16")
            projected = T.alloc_shared((d, n), "float32")
            raw = T.alloc_shared((d, 256), "float16")
            ar = T.alloc_shared((32 * n,), "float16")
            zr = T.alloc_shared((32 * n,), "float16")
            a = T.make_tensor_from_addr(T.address_of(ar[0]), (32, n), "float16", storage_scope="shared.dyn")
            z = T.make_tensor_from_addr(T.address_of(zr[0]), (32, n), "float16", storage_scope="shared.dyn")
            query = T.alloc_shared((32, n), "float32")
            output = T.alloc_shared((32, 256), "float32")
            scores = T.alloc_shared((32, d), "float16")
            T.annotate_layout(
                {
                    mq: make_hmx_weight_layout(mq, True),
                    mk: make_hmx_weight_layout(mk, True),
                    mv: make_hmx_weight_layout(mv, True),
                    mo: make_hmx_weight_layout(mo, True),
                    k: make_hmx_activation_layout(k),
                    raw: make_hmx_activation_layout(raw),
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_output_layout(z),
                    scores: make_hmx_output_layout(scores),
                }
            )
            if worker == 0:
                T.dma_copy(wk, tk)
                if objects:
                    T.dma_copy(wa, ta)
            if worker == 1:
                if objects:
                    T.dma_copy(wp, tp)
                T.dma_copy(wv, tv)
            if worker == 2:
                T.dma_copy(wq, tq)
            if worker == 3:
                T.dma_copy(wo, to)
            T.dma_wait()
            if worker == 0:
                _input(k, key, kp, 0, rows, d, n)
                T.gemm(k, mk, projected, transpose_B=True, clear_accum=True)
                _heads(keys, projected, bk, d, True)
            if worker == 1:
                T.fill(raw, 0)
                T.copy(key, raw[:rows, :])
                if objects:
                    mp = T.make_tensor_from_addr(T.address_of(tp[0]), (n, 256), "float16", storage_scope="shared.dyn")
                    T.annotate_layout({mp: make_hmx_weight_layout(mp, True)})
                    T.gemm(raw, mp, projected, transpose_B=True, clear_accum=True)
                    for i, j in T.Parallel(d, n):
                        projected[i, j] += bp[j]
                    T.copy(projected, k)
                    T.gemm(k, mv, projected, transpose_B=True, clear_accum=True)
                else:
                    T.gemm(raw, mv, projected, transpose_B=True, clear_accum=True)
                _heads(values, projected, bv, d, False)
            T.sync_grid()
            for i in T.serial(T.ceildiv(stop - first, 32 * workers)):
                base = first + (i * workers + worker) * 32
                if base < stop:
                    _input(a, x, pos, base, stop, 32, n)
                    T.gemm(a, mq, query, transpose_B=True, clear_accum=True)
                    for r, j in T.Parallel(32, n):
                        query[r, j] += bq[j]
                    T.copy(query, z)
                    for h in T.serial(8):
                        qh = T.make_tensor_from_addr(T.address_of(zr[h * 32 * d]), (32, d), "float16", storage_scope="shared.dyn")
                        kh = T.make_tensor_from_addr(T.address_of(keys[h * d * d]), (d, d), "float16", storage_scope="shared.dyn")
                        vh = T.make_tensor_from_addr(T.address_of(values[h * d * d]), (d, d), "float16", storage_scope="shared.dyn")
                        out = T.make_tensor_from_addr(T.address_of(ar[h * 32 * d]), (32, d), "float16", storage_scope="shared.dyn")
                        T.annotate_layout(
                            {
                                qh: make_hmx_activation_layout(qh),
                                kh: make_hmx_weight_layout(kh, True),
                                vh: make_hmx_weight_layout(vh, False),
                                out: make_hmx_output_layout(out),
                            }
                        )
                        T.gemm(qh, kh, scores, transpose_B=True, clear_accum=True)
                        masked_softmax(scores, None, None, 32, d, d, 32, rows, q10=q10)
                        T.gemm(scores, vh, out, clear_accum=True)
                    if objects:
                        T.gemm(a, mo, query, transpose_B=True, clear_accum=True)
                        for r, j in T.Parallel(32, n):
                            query[r, j] += bo[j]
                        for r in T.serial(T.min(32, stop - base)):
                            for j in T.Parallel(256):
                                query[r, j] += x[base + r, j]
                                query[r, 256 + j] += pos[base + r, j]
                        T.copy(query, z)
                        ma = T.make_tensor_from_addr(T.address_of(ta[0]), (256, n), "float16", storage_scope="shared.dyn")
                        T.annotate_layout({ma: make_hmx_weight_layout(ma, True)})
                        T.gemm(z, ma, output, transpose_B=True, clear_accum=True)
                        for r, j in T.Parallel(32, 256):
                            output[r, j] += ba[j]
                    else:
                        T.gemm(a, mo, output, transpose_B=True, clear_accum=True)
                        for r in T.serial(T.min(32, stop - base)):
                            for j in T.Parallel(256):
                                output[r, j] = output[r, j] + bo[j] + x[base + r, j]
                    normalize(output, g, b, 32, 256)
                    for r in T.serial(T.min(32, stop - base)):
                        for j in T.Parallel(256):
                            y[base + r, j] = output[r, j]

    return attend


def selected_attention(objects, workers):
    return small_attention(objects, workers, selected=True)
