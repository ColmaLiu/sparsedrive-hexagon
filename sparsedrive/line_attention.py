"""Map attention keeps each head's complete padded matrix in VTCM."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout, make_hmx_output_layout
from .common import masked_softmax, normalize, q10_attention


def compact_attention(post, workers):
    return line_attention(post, workers, active=64)


def retained_attention(post, workers):
    return line_attention(post, workers, active=80)


def line_attention(post, workers, *, active=100):
    pad = (active + 31) // 32 * 32
    # Four workers take two heads each. Share output projection for fused normalization and on v79.
    team = 4 if workers == 6 else workers
    m = 32 if workers == 6 or post or active < 100 else pad
    affine = 6 if post else 4
    q10 = q10_attention(workers)

    @T.macro
    def narrow(t, dst, bias, which: int, h, slots):
        for i, j in T.Parallel(pad, 32):
            t[i, j] = t[i, j] + bias[which, h * 32 + j]
        if active < 100 and which != 0:
            # Keep the original reduction order for softmax and value mixing.
            # Scatter complete FP32 vectors before rounding and packing. A
            # scatter into the packed matrix splits each row into scalar pairs.
            full = T.alloc_shared((128, 32), "float32")
            T.clear(full)
            for r in T.serial(active):
                row = T.Cast("int32", slots[r])
                for j in T.Parallel(32):
                    full[row, j] = t[r, j]
            T.copy(full, dst)
        else:
            T.copy(t, dst)

    @T.prim_func
    def attend_lines(
        out: T.Tensor((active, 256), "float32"),
        x: T.Tensor((active, 256), "float32"),
        pos: T.Tensor((active, 256), "float32"),
        key: T.Tensor((1,), "float32"),
        kp: T.Tensor((1,), "float32"),
        weight: T.Tensor((4 * 256 * 256,), "float16"),
        bias: T.Tensor((affine, 256), "float32"),
        mask: T.Tensor((pad,), "float32"),
        keys: T.int32,
    ):
        T.annotate_pass_configs({"tl.enable_fast_math": q10, "tl.hexagon_exp2_q10": q10})
        with T.Kernel(team, num_workers=team) as worker:
            T.annotate_dma_only(weight)
            panels = T.alloc_global((4 * 256 * 256,), "float16", scope="global.vtcm")
            features = T.alloc_global((3 * pad * 256,), "float16", scope="global.vtcm")
            merged = T.alloc_global((pad * 256,), "float16", scope="global.vtcm")
            aq = T.make_tensor_from_addr(T.address_of(features[0]), (pad, 256), "float16", storage_scope="shared.dyn")
            ak = T.make_tensor_from_addr(T.address_of(features[pad * 256]), (pad, 256), "float16", storage_scope="shared.dyn")
            av = T.make_tensor_from_addr(T.address_of(features[2 * pad * 256]), (pad, 256), "float16", storage_scope="shared.dyn")
            mix = T.make_tensor_from_addr(T.address_of(merged[0]), (pad, 256), "float16", storage_scope="shared.dyn")
            wo = T.make_tensor_from_addr(T.address_of(panels[3 * 256 * 256]), (256, 256), "float16", storage_scope="shared.dyn")
            t = T.alloc_shared((pad, 32), "float32")
            rows = T.alloc_shared((pad, 256), "float32")
            q = T.alloc_shared((pad, 32), "float16")
            k = T.alloc_shared((128, 32), "float16")
            v = T.alloc_shared((128, 32), "float16")
            scores = T.alloc_shared((pad, 128), "float16")
            inv = T.alloc_shared((pad,), "float32")
            result = T.alloc_shared((m, 256), "float16")
            T.annotate_layout(
                {
                    aq: make_hmx_activation_layout(aq),
                    ak: make_hmx_activation_layout(ak),
                    av: make_hmx_activation_layout(av),
                    scores: make_hmx_output_layout(scores),
                    mix: make_hmx_activation_layout(mix),
                    wo: make_hmx_weight_layout(wo, True),
                    result: make_hmx_output_layout(result),
                }
            )
            if worker == 3:
                T.dma_copy(weight, panels)
            kx = T.make_tensor_from_addr(key.data, (keys, 256))
            kpos = T.make_tensor_from_addr(kp.data, (active if active < 100 else keys, 256))
            if worker == 0:
                for i, j in T.Parallel(pad, 256):
                    rows[i, j] = T.if_then_else(i < active, x[i, j] + pos[i, j], T.float32(0))
                T.copy(rows, aq)
            if active < 100:
                # Keep the 33 cached features associated with their original
                # slots. Their updated positions are already in compact order.
                valid = T.alloc_shared((128,), "float32")
                T.fill(valid, T.float32(-1e30))
                if active < pad:
                    T.clear(rows)
                for i in T.serial(active):
                    src = T.if_then_else(keys == 33, T.Cast("int32", mask[i]), i)
                    if src < keys:
                        valid[T.Cast("int32", mask[i])] = T.float32(0)
                    if worker == 1 or worker == 2:
                        if src < keys:
                            for j in T.Parallel(256):
                                rows[i, j] = kx[src, j] + T.if_then_else(worker == 1, kpos[i, j], T.float32(0))
                        else:
                            for j in T.Parallel(256):
                                rows[i, j] = T.float32(0)
                if worker == 1:
                    T.copy(rows, ak)
                if worker == 2:
                    T.copy(rows, av)
            else:
                valid = mask
                if worker == 1:
                    for i, j in T.Parallel(pad, 256):
                        rows[i, j] = T.if_then_else(i < keys, kx[i, j] + kpos[i, j], T.float32(0))
                    T.copy(rows, ak)
                if worker == 2:
                    for i, j in T.Parallel(pad, 256):
                        rows[i, j] = T.if_then_else(i < keys, kx[i, j], T.float32(0))
                    T.copy(rows, av)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(8, team)):
                h = i * team + worker
                if h < 8:
                    wq = T.make_tensor_from_addr(T.address_of(panels[h * 8192]), (32, 256), "float16", storage_scope="shared.dyn")
                    wk = T.make_tensor_from_addr(T.address_of(panels[(h + 8) * 8192]), (32, 256), "float16", storage_scope="shared.dyn")
                    wv = T.make_tensor_from_addr(T.address_of(panels[(h + 16) * 8192]), (32, 256), "float16", storage_scope="shared.dyn")
                    T.annotate_layout(
                        {wq: make_hmx_weight_layout(wq, True), wk: make_hmx_weight_layout(wk, True), wv: make_hmx_weight_layout(wv, True)}
                    )
                    T.gemm(aq, wq, t, transpose_B=True, clear_accum=True)
                    narrow(t, q, bias, 0, h, mask)
                    T.gemm(ak, wk, t, transpose_B=True, clear_accum=True)
                    narrow(t, k, bias, 1, h, mask)
                    T.gemm(av, wv, t, transpose_B=True, clear_accum=True)
                    narrow(t, v, bias, 2, h, mask)
                    T.gemm(q, k, scores, transpose_B=True, clear_accum=True)
                    masked_softmax(scores, valid, inv, pad, 128, 32, active, keys)
                    if active < 100:  # noqa: SIM102 - specialize before reading the dynamic mask
                        # Source slots are sorted. A prefix with no history
                        # has no valid temporal value to add to the residual.
                        if keys == 33 and mask[0] >= T.float32(33):
                            T.clear(inv)
                    T.gemm(scores, v, t, clear_accum=True)
                    for row, j in T.Parallel(pad, 32):
                        t[row, j] = t[row, j] * inv[row]
                    T.copy(t, mix[:, h * 32 : h * 32 + 32])
            T.sync_grid()
            if m == 32:
                if worker * m < active:
                    start = worker * m
                    T.gemm(mix[start : start + m, :], wo, result, transpose_B=True, clear_accum=True)
                    T.copy(result, rows[:m, :])
                    if post:
                        gain = T.make_tensor_from_addr(T.address_of(bias[4, 0]), (256,), "float32")
                        shift = T.make_tensor_from_addr(T.address_of(bias[5, 0]), (256,), "float32")
                        tile = T.alloc_shared((1, 256), "float32")
                        for i in T.serial(T.min(m, active - start)):
                            for j in T.Parallel(256):
                                tile[0, j] = rows[i, j] + bias[3, j] + x[start + i, j]
                            normalize(tile, gain, shift, 1, 256)
                            for j in T.Parallel(256):
                                out[start + i, j] = tile[0, j]
                    else:
                        for i in T.serial(T.min(m, active - start)):
                            for j in T.Parallel(256):
                                out[start + i, j] = rows[i, j] + bias[3, j] + x[start + i, j]
            elif worker == 0:
                T.gemm(mix, wo, result, transpose_B=True, clear_accum=True)
                T.copy(result, rows)
                for i, j in T.Parallel(active, 256):
                    out[i, j] = rows[i, j] + bias[3, j] + x[i, j]

    return attend_lines
