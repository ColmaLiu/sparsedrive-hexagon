"""Fused detection attention from feature and position rows to the next 256 channels."""

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.env import current_environment
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout, make_hmx_activation_layout, make_hmx_output_layout

from .detection_rows import INVERSE, SLOTS
from .common import q10_attention, masked_softmax, normalize as normalize_rows


def detection_queries(keys, normalize, rows, workers):
    """Schedule a static number of queries against the full chosen bank."""
    return detection_attention(keys, normalize, workers, rows=rows)


def selected_queries(keys, normalize, rows, workers):
    """Use compact queries with keys in their original reduction positions."""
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
    full, tail = divmod(rows, 64 * workers)
    # A changed HMX reduction tree can perturb later cache decisions.
    # Preserve masked slots in the product, including the cold temporal bank.
    bank = 900 if selected and keys == 600 else keys
    nk = (bank + 63) // 64 * 64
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
        for i, j in T.Parallel(64, 256):
            values[i, j] = T.if_then_else(base + i < stop, features[base + i, j], T.float32(0))
        T.copy(values, a[:, :256])
        for i, j in T.Parallel(64, 256):
            values[i, j] = T.if_then_else(base + i < stop, positions[base + i, j], T.float32(0))
        T.copy(values, a[:, 256:])

    @T.macro
    def head_part(z, part, bias, h):
        T.copy(z[:, h * 64 : h * 64 + 64], part)
        for i, j in T.Parallel(64, 64):
            part[i, j] = part[i, j] + bias[h * 64 + j]

    @T.macro
    def skip(z, values, bias, features, base, count, offset):
        T.copy(z[:, offset : offset + 256], values)
        for i, j in T.Parallel(64, 256):
            values[i, j] = values[i, j] + bias[j + offset] + T.if_then_else(i < count, features[base + i, j], T.float32(0))
        T.copy(values, z[:, offset : offset + 256])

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
            a = T.alloc_shared((64, 512), "float16", align=2048)
            z = T.alloc_shared((64, 512), "float16", align=2048)
            f = T.alloc_shared((64, 256), "float16", align=2048)
            q = T.alloc_shared((64, 64), "float16", align=2048)
            scores = T.alloc_shared((64, nk), "float16")
            result = T.alloc_shared((64, 64), "float16", align=2048)
            inv = T.alloc_shared((64,), "float32")
            values = T.alloc_shared((64, 256), "float32")
            part = T.alloc_shared((64, 64), "float32")
            if stage:
                features = T.alloc_shared((64, 256), "float32")
                positions = T.alloc_shared((64, 256), "float32")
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
                    scores: make_hmx_activation_layout(scores),
                    result: make_hmx_output_layout(result),
                }
            )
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
            if selected:
                valid = T.make_tensor_from_addr(T.address_of(mask[INVERSE]), (nk,), "float32")
            for i in T.serial(T.ceildiv(bank, 64 * workers)):
                r = (i * workers + worker) * 64
                if r < bank:
                    if selected:
                        for row in T.serial(64):
                            src = T.Cast("int32", valid[r + row])
                            if src >= 0:
                                for j in T.vectorized(256):
                                    features[row, j] = key[r + row if keys == 384 else src, j]
                                    positions[row, j] = pos[src, j]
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
                        T.copy(part, keys_h[r : r + 64, :])
                    if cold == 0:
                        T.copy(a[:, :256], f)
                        T.gemm(f, pw, a, transpose_B=True, clear_accum=True)
                        for h in T.serial(8):
                            head_part(a, part, bp, h)
                            T.copy(part, a[:, h * 64 : h * 64 + 64])
                    T.gemm(a, vw, z, transpose_B=True, clear_accum=True)
                    for h in T.serial(8):
                        vals_h = T.make_tensor_from_addr(T.address_of(vb[h * nk * 64]), (nk, 64), "float16", storage_scope="shared.dyn")
                        T.annotate_layout({vals_h: make_hmx_weight_layout(vals_h, False)})
                        head_part(z, part, bv, h)
                        T.copy(part, vals_h[r : r + 64, :])
            if stage:
                T.dma_wait()
            T.sync_grid()
            # All heads share K and V. A worker owns the complete output stripe.
            for i in T.serial(full + int(tail != 0)):
                # Distribute the final partial group evenly between workers.
                # Only the live rows of each 64-row tile may reach the output.
                count = T.if_then_else(i == full, tail // workers, 64)
                r = i * workers * 64 + worker * count
                if stage:
                    # Load each valid row once. Both the query projection
                    # and the residual use this zero-padded tile.
                    for row in T.serial(64):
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
                    k = T.make_tensor_from_addr(T.address_of(kb[h * nk * 64]), (nk, 64), "float16", storage_scope="shared.dyn")
                    v = T.make_tensor_from_addr(T.address_of(vb[h * nk * 64]), (nk, 64), "float16", storage_scope="shared.dyn")
                    T.annotate_layout({k: make_hmx_weight_layout(k, True), v: make_hmx_weight_layout(v, False)})
                    head_part(z, part, bq, h)
                    T.copy(part, q)
                    T.gemm(q, k, scores, transpose_B=True, clear_accum=True)
                    if selected:
                        masked_softmax(scores, valid, inv, 64, nk, 64, count, bank, 0)
                    else:
                        masked_softmax(scores, mask, inv, 64, nk, 64, count, keys, nk - 64)
                    T.gemm(scores, v, result, clear_accum=True)
                    T.copy(result, part)
                    for row, j in T.Parallel(64, 64):
                        part[row, j] = part[row, j] * inv[row]
                    T.copy(part, a[:, h * 64 : h * 64 + 64])
                T.gemm(a, ow, z, transpose_B=True, clear_accum=True)
                if stage:
                    skip(z, values, bo, features, 0, 64, 0)
                    skip(z, values, bo, positions, 0, 64, 256)
                else:
                    skip(z, values, bo, x, r, count, 0)
                    skip(z, values, bo, p, r, count, 256)
                T.gemm(z, aw, f, transpose_B=True, clear_accum=True)
                T.copy(f, values)
                for row, j in T.Parallel(64, 256):
                    values[row, j] = values[row, j] + ba[j]
                if normalize:
                    gain = T.make_tensor_from_addr(T.address_of(ba[256]), (256,), "float32")
                    bias = T.make_tensor_from_addr(T.address_of(ba[512]), (256,), "float32")
                    normalize_rows(values, gain, bias, 64, 256)
                for row, j in T.Parallel(64, 256):
                    if row < count:
                        out[r + row, j] = values[row, j]

    return attend
