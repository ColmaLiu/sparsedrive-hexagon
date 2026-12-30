"""Fused detection attention from feature and position rows to the next 256 channels."""

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.env import current_environment
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout, make_hmx_activation_layout, make_hmx_output_layout

from .detection_rows import SLOTS
from .common import q10_attention, masked_softmax, normalize as normalize_rows


def detection_queries(keys, normalize, rows, workers):
    """Schedule a static number of queries against the full chosen bank."""
    return detection_attention(keys, normalize, workers, rows=rows)


def selected_queries(keys, normalize, rows, workers):
    """Use compact queries and the leading survivors of the history bank."""
    return detection_attention(keys, normalize, workers, rows=rows, selected=True)


def detection_attention(keys, normalize, workers, *, rows=900, selected=False):
    """Project K and V once, then mix and merge up to 64 queries per worker."""
    if keys not in (900, 600, 384) or workers not in (4, 6):
        raise ValueError("Invalid detection attention geometry")
    if selected and (workers != 4 or keys not in (600, 384) or rows > 600):
        raise ValueError("Invalid selected attention geometry")
    if normalize and keys != (600 if selected else 900):
        raise ValueError("Only self-attention includes normalization")
    # Query rows are independent of the K/V bank. Each worker must
    # receive a whole number of rows in the final partial group.
    if not 0 < rows <= 900 or rows % workers:
        raise ValueError("Expected a detection query stripe")
    tile = 32 if selected else 64
    full, tail = divmod(rows, tile * workers)
    history = selected and keys == 384
    nk = (keys + 63) // 64 * 64
    mask_size = SLOTS if selected else nk
    pos_rows = 600 if selected else keys
    params = 768 if normalize else 256
    # Both targets evaluate fast half exp2 in a single HVX register.
    fast = current_environment().get("HEXAGON_DSP_ARCH") in ("v73", "v79")

    # Four workers have room to retain the FP32 rows for the residual.
    q10 = q10_attention(workers)
    stage = workers == 4 and current_environment().get("HEXAGON_DSP_ARCH") == "v73"

    @T.macro
    def concatenate(a, values, features, positions, base, stop):
        for i, j in T.Parallel(tile, 256):
            values[i, j] = T.if_then_else(base + i < stop, features[base + i, j], T.float32(0))
        T.copy(values, a[:, :256])
        for i, j in T.Parallel(tile, 256):
            values[i, j] = T.if_then_else(base + i < stop, positions[base + i, j], T.float32(0))
        T.copy(values, a[:, 256:])

    @T.macro
    def head_part(z, part, bias, h):
        T.copy(z[:, h * 64 : h * 64 + 64], part)
        for i, j in T.Parallel(tile, 64):
            part[i, j] = part[i, j] + bias[h * 64 + j]

    @T.macro
    def skip(z, values, bias, features, base, count, offset):
        T.copy(z[:, offset : offset + 256], values)
        for i, j in T.Parallel(tile, 256):
            values[i, j] = values[i, j] + bias[j + offset] + T.if_then_else(i < count, features[base + i, j], T.float32(0))
        T.copy(values, z[:, offset : offset + 256])

    @T.macro
    def store_v(storage, projected, part, bias, h, r, width: int):
        # V tiles are column-major. The stride between column tiles
        # depends on this frame's padded history width.
        vals_h = T.make_tensor_from_addr(T.address_of(storage[h * nk * 64]), (width, 64), "float16", storage_scope="shared.dyn")
        T.annotate_layout({vals_h: make_hmx_weight_layout(vals_h, False)})
        head_part(projected, part, bias, h)
        T.copy(part, vals_h[r : r + tile, :])

    @T.macro
    def compact_product(q, kb, vb, h, result, inv, count, live, width: int):
        k = T.make_tensor_from_addr(T.address_of(kb[h * nk * 64]), (width, 64), "float16", storage_scope="shared.dyn")
        v = T.make_tensor_from_addr(T.address_of(vb[h * nk * 64]), (width, 64), "float16", storage_scope="shared.dyn")
        logits = T.alloc_shared((tile, width), "float16")
        T.annotate_layout(
            {k: make_hmx_weight_layout(k, True), v: make_hmx_weight_layout(v, False), logits: make_hmx_activation_layout(logits)}
        )
        T.gemm(q, k, logits, transpose_B=True, clear_accum=True)
        masked_softmax(logits, None, inv, tile, width, 64, count, live, -2)
        T.gemm(logits, v, result, clear_accum=True)

    @T.prim_func
    def attend(
        out: T.Tensor((rows, 256), "float32"),
        x: T.Tensor((rows, 256), "float32"),
        p: T.Tensor((rows, 256), "float32"),
        key: T.Tensor((keys, 256), "float32"),
        pos: T.Tensor((pos_rows, 256), "float32"),
        wq: T.Tensor((512 * 512,), "float16"),
        bq: T.Tensor((512,), "float32"),
        wk: T.Tensor((512 * 512,), "float16"),
        bk: T.Tensor((512,), "float32"),
        wv: T.Tensor((512 * 512,), "float16"),
        bv: T.Tensor((512,), "float32"),
        wp: T.Tensor((512 * 256,), "float16"),
        bp: T.Tensor((512,), "float32"),
        wo: T.Tensor((512 * 512,), "float16"),
        bo: T.Tensor((512,), "float32"),
        wa: T.Tensor((512 * 256,), "float16"),
        ba: T.Tensor((params,), "float32"),
        mask: T.Tensor((mask_size,), "float32"),
        cold: T.int32,
    ):
        # Only the four-worker v73 path opts into a Q10 cubic for exp2.
        # Preserve tiny probabilities down to the last half subnormal.
        T.annotate_pass_configs({"tl.enable_fast_math": fast, "tl.hexagon_exp2_q10": q10})
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(wq, wk, wv, wp, wo, wa)
            tq = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tk = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tv = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            tp = T.alloc_global((512 * 256,), "float16", scope="global.vtcm")

            t0 = T.alloc_global((512 * 512,), "float16", scope="global.vtcm")
            t1 = T.alloc_global((512 * 256,), "float16", scope="global.vtcm")

            kb = T.alloc_global((8 * nk * 64,), "float16", scope="global.vtcm")
            vb = T.alloc_global((8 * nk * 64,), "float16", scope="global.vtcm")
            a = T.alloc_shared((tile, 512), "float16", align=2048)
            z = T.alloc_shared((tile, 512), "float16", align=2048)
            f = T.alloc_shared((tile, 256), "float16", align=2048)
            q = T.alloc_shared((tile, 64), "float16", align=2048)
            if not selected:
                scores = T.alloc_shared((tile, nk), "float16")
            result = T.alloc_shared((tile, 64), "float16", align=2048)
            inv = T.alloc_shared((tile,), "float32")
            values = T.alloc_shared((tile, 256), "float32")
            part = T.alloc_shared((tile, 64), "float32")
            if stage:
                features = T.alloc_shared((tile, 256), "float32")
                positions = T.alloc_shared((tile, 256), "float32")
            qw = T.make_tensor_from_addr(T.address_of(tq[0]), (512, 512), "float16", storage_scope="shared.dyn")
            kw = T.make_tensor_from_addr(T.address_of(tk[0]), (512, 512), "float16", storage_scope="shared.dyn")
            vw = T.make_tensor_from_addr(T.address_of(tv[0]), (512, 512), "float16", storage_scope="shared.dyn")
            pw = T.make_tensor_from_addr(T.address_of(tp[0]), (512, 256), "float16", storage_scope="shared.dyn")
            ow = T.make_tensor_from_addr(T.address_of(t0[0]), (512, 512), "float16", storage_scope="shared.dyn")
            aw = T.make_tensor_from_addr(T.address_of(t1[0]), (256, 512), "float16", storage_scope="shared.dyn")
            T.annotate_layout(
                {
                    qw: make_hmx_weight_layout(qw, True),
                    kw: make_hmx_weight_layout(kw, True),
                    vw: make_hmx_weight_layout(vw, True),
                    pw: make_hmx_weight_layout(pw, True),
                    ow: make_hmx_weight_layout(ow, True),
                    aw: make_hmx_weight_layout(aw, True),
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_activation_layout(z),
                    f: make_hmx_activation_layout(f),
                    q: make_hmx_activation_layout(q),
                    result: make_hmx_output_layout(result),
                }
            )
            if not selected:
                T.annotate_layout({scores: make_hmx_activation_layout(scores)})
            # The K/V bank only needs three projections. On v73, overlap
            # the other three transfers with construction of that bank.
            if worker == 0:
                T.dma_copy(wk, tk)
            if worker == 1:
                T.dma_copy(wv, tv)
            if worker == 2:
                T.dma_copy(wp, tp)
            if stage:
                T.dma_wait()
                T.sync_grid()
            if worker == 3:
                T.dma_copy(wq, tq)
            if worker == 0:
                T.dma_copy(wo, t0)
            if worker == 1:
                T.dma_copy(wa, t1)
            if not stage:
                T.dma_wait()
                T.sync_grid()
            if history:
                # Selection preserves original indices. All retained keys
                # below 384 thus precede all other retained rows.
                live = T.Cast("int32", mask[600])
            else:
                live = keys
            for i in T.serial(T.ceildiv(keys, tile * workers)):
                r = (i * workers + worker) * tile
                if r < (T.max(256, (live + 63) // 64 * 64) if history else nk):
                    if history:
                        for row in T.serial(tile):
                            if r + row < live:
                                src = T.Cast("int32", mask[r + row])
                                for j in T.vectorized(256):
                                    features[row, j] = key[src, j]
                                    positions[row, j] = pos[r + row, j]
                            else:
                                for j in T.vectorized(256):
                                    features[row, j] = T.float32(0)
                                    positions[row, j] = T.float32(0)
                        T.copy(features, a[:, :256])
                        T.copy(positions, a[:, 256:])
                    else:
                        concatenate(a, values, key, pos, r, keys)
                    T.gemm(a, kw, z, transpose_B=True, clear_accum=True)
                    for h in T.serial(8):
                        keys_h = T.make_tensor_from_addr(T.address_of(kb[h * nk * 64]), (nk, 64), "float16", storage_scope="shared.dyn")
                        T.annotate_layout({keys_h: make_hmx_weight_layout(keys_h, True)})
                        head_part(z, part, bk, h)
                        T.copy(part, keys_h[r : r + tile, :])
                    if cold == 0:
                        T.copy(a[:, :256], f)
                        T.gemm(f, pw, a, transpose_B=True, clear_accum=True)
                        for h in T.serial(8):
                            head_part(a, part, bp, h)
                            T.copy(part, a[:, h * 64 : h * 64 + 64])
                    T.gemm(a, vw, z, transpose_B=True, clear_accum=True)
                    for h in T.serial(8):
                        if history:
                            if live <= 256:
                                store_v(vb, z, part, bv, h, r, 256)
                            elif live <= 320:
                                store_v(vb, z, part, bv, h, r, 320)
                            else:
                                store_v(vb, z, part, bv, h, r, 384)
                        else:
                            store_v(vb, z, part, bv, h, r, nk)
            if stage:
                T.dma_wait()
            T.sync_grid()
            # All heads share K and V. A worker owns the complete output stripe.
            for i in T.serial(full + int(tail != 0)):
                # Distribute the final partial group evenly between workers.
                # Only the live rows of each partial tile may reach the output.
                count = T.if_then_else(i == full, tail // workers, tile)
                r = i * workers * tile + worker * count
                if stage:
                    # Load each valid row once. Both the query projection
                    # and the residual use this zero-padded tile.
                    for row in T.serial(tile):
                        if row < count:
                            for j in T.vectorized(256):
                                features[row, j] = x[r + row, j]
                                positions[row, j] = p[r + row, j]
                        else:
                            for j in T.vectorized(256):
                                features[row, j] = T.float32(0)
                                positions[row, j] = T.float32(0)
                    T.copy(features, a[:, :256])
                    T.copy(positions, a[:, 256:])
                else:
                    stop = r + count
                    concatenate(a, values, x, p, r, stop)
                T.gemm(a, qw, z, transpose_B=True, clear_accum=True)
                for h in T.serial(8):
                    head_part(z, part, bq, h)
                    T.copy(part, q)
                    if history:
                        if live <= 256:
                            compact_product(q, kb, vb, h, result, inv, count, live, 256)
                        elif live <= 320:
                            compact_product(q, kb, vb, h, result, inv, count, live, 320)
                        else:
                            compact_product(q, kb, vb, h, result, inv, count, live, 384)
                    elif selected:
                        compact_product(q, kb, vb, h, result, inv, count, live, nk)
                    else:
                        k = T.make_tensor_from_addr(T.address_of(kb[h * nk * 64]), (nk, 64), "float16", storage_scope="shared.dyn")
                        v = T.make_tensor_from_addr(T.address_of(vb[h * nk * 64]), (nk, 64), "float16", storage_scope="shared.dyn")
                        T.annotate_layout({k: make_hmx_weight_layout(k, True), v: make_hmx_weight_layout(v, False)})
                        T.gemm(q, k, scores, transpose_B=True, clear_accum=True)
                        masked_softmax(scores, mask, inv, 64, nk, 64, count, keys, nk - 64)
                        T.gemm(scores, v, result, clear_accum=True)
                    T.copy(result, part)
                    for row, j in T.Parallel(tile, 64):
                        part[row, j] = part[row, j] * inv[row]
                    T.copy(part, a[:, h * 64 : h * 64 + 64])
                T.gemm(a, ow, z, transpose_B=True, clear_accum=True)
                if stage:
                    skip(z, values, bo, features, 0, tile, 0)
                    skip(z, values, bo, positions, 0, tile, 256)
                else:
                    skip(z, values, bo, x, r, count, 0)
                    skip(z, values, bo, p, r, count, 256)
                T.gemm(z, aw, f, transpose_B=True, clear_accum=True)
                T.copy(f, values)
                for row, j in T.Parallel(tile, 256):
                    values[row, j] = values[row, j] + ba[j]
                if normalize:
                    gain = T.make_tensor_from_addr(T.address_of(ba[256]), (256,), "float32")
                    bias = T.make_tensor_from_addr(T.address_of(ba[512]), (256,), "float32")
                    normalize_rows(values, gain, bias, tile, 256)
                for row, j in T.Parallel(tile, 256):
                    if row < count:
                        out[r + row, j] = values[row, j]

    return attend
