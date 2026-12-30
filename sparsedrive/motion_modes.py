"""Encode the six agent destinations or eighteen ego paths and predict both outputs."""

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_output_layout, make_hmx_weight_layout

from .common import anchor_layer, prediction
from .dense import tiles
from .motion_history import INDEX, BEGIN


def mode_weights(params, module, name):
    enc = "head.motion_plan_head." + name + "_anchor_encoder."
    weights = [tiles(np.asarray(params[enc + i]["weight"])) for i in ("0", "3")]
    affine = np.zeros((6, 3, 256), "f")
    affine[0, 0] = params[enc + "0"]["bias"]
    affine[0, 1] = params[enc + "2"]["gamma"]
    affine[0, 2] = params[enc + "2"]["beta"]
    affine[1, 0] = params[enc + "3"]["bias"]
    data = params[module]
    for branch in ("cls", "reg"):
        prefix = f"{name}_{branch}_"
        for i in range(2):
            index = len(weights)
            linear = prefix + f"linear{i}"
            weights.append(tiles(np.asarray(data[linear + "_weight"])))
            affine[index, 0] = data[linear + "_bias"]
            if branch == "cls":
                affine[index, 1] = data[f"{prefix}norm{i}_gamma"]
                affine[index, 2] = data[f"{prefix}norm{i}_beta"]
    return np.concatenate(weights), affine


@T.macro
def wave(out, row, start, inv, angle):
    """Evaluate 64 sine and cosine pairs after reduction to [-pi/2, pi/2]."""
    sine = T.alloc_shared((64,), "float32")
    cosine = T.alloc_shared((64,), "float32")
    for j in T.Parallel(64):
        x = angle * inv[j]
        scaled = x * T.float32(1 / np.pi)
        periods = T.Cast("int32", scaled + T.if_then_else(x < 0, T.float32(-0.5), T.float32(0.5)))
        n = T.Cast("float32", periods)
        # The leading part of pi has an exact product throughout the input range.
        r = x - n * T.float32(3.140625) - n * T.float32(np.pi - 3.140625)
        t = r * r
        sign = T.if_then_else(periods % 2 == 0, T.float32(1), T.float32(-1))
        s = T.float32(1 / 362880) - t * T.float32(1 / 39916800)
        s = s * t - T.float32(1 / 5040)
        s = s * t + T.float32(1 / 120)
        s = s * t - T.float32(1 / 6)
        sine[j] = sign * r * (T.float32(1) + t * s)
        c = t * T.float32(1 / 479001600) - T.float32(1 / 3628800)
        c = c * t + T.float32(1 / 40320)
        c = c * t - T.float32(1 / 720)
        c = c * t + T.float32(1 / 24)
        c = c * t - T.float32(0.5)
        cosine[j] = sign * (T.float32(1) + t * c)
    for j in T.serial(64):
        out[row, start + 2 * j] = sine[j]
        out[row, start + 2 * j + 1] = cosine[j]


@T.macro
def _encode(values, prior, inv, cls, box, base, rows, index=None):
    # Six consecutive destinations share a class and heading. The ego
    # has 18 unrotated destinations, three commands with six modes each.
    offset = T.alloc_local((1,), "int32")
    best = T.alloc_local((1,), "int32")
    cos = T.alloc_local((1,), "float32")
    sin = T.alloc_local((1,), "float32")
    object_id = T.alloc_local((1,), "int32")
    plan = rows == 18 if index is None else T.bool(False)
    xy = T.make_tensor_from_addr(prior.data, (60 if index is not None else T.if_then_else(rows == 18, 18, 60), 2), "float32")
    offset[0] = 0
    cos[0] = T.float32(1)
    sin[0] = T.float32(0)
    for i in T.serial(64):
        r = base + i
        if r < rows:
            if not plan and (i == 0 or r % 6 == 0):
                object_id[0] = r // 6 if index is None else index[BEGIN + r // 6]
                idx = object_id[0]
                best[0] = 0
                for j in T.serial(1, 10):
                    if cls[idx, j] > cls[idx, best[0]]:
                        best[0] = j
                offset[0] = best[0] * 6
                angle = T.atan2(box[idx, 6], box[idx, 7])
                cos[0] = T.cos(angle)
                sin[0] = T.sin(angle)
            p = T.if_then_else(plan, r, offset[0] + r % 6)
            x = xy[p, 0] * cos[0] - xy[p, 1] * sin[0]
            y = xy[p, 0] * sin[0] + xy[p, 1] * cos[0]
            wave(values, i, 0, inv, T.float32(2 * np.pi) * y)
            wave(values, i, 128, inv, T.float32(2 * np.pi) * x)
        else:
            for j in T.Parallel(256):
                values[i, j] = T.float32(0)


@T.macro
def _scatter(dst, tile, bias, base, rows, width: int, index, objects: int = 900):
    # Decoding and collision tests address the original object, including
    # the special first object. Only the ego query has no object modes.
    out = T.make_tensor_from_addr(dst.data, (objects * 6, width), "float32")
    # The wider head uses 24 columns. Unpack the first tile column to
    # cached memory before scattering each selected row to its object.
    values = T.alloc_local((64, 32), "float32")
    offset = T.alloc_local((1,), "int32")
    T.copy(tile[:, :32], values)
    for r in T.serial(64):
        if base + r < rows:
            i = (base + r) // 6
            row = index[BEGIN + i]
            offset[0] = 6 * row + (base + r) % 6
            for j in T.serial(width):
                out[offset[0], j] = values[r, j] + bias[j]


def predict_modes(workers, *, selected=False, objects=900):
    limit_type = T.Tensor((INDEX,), "int32") if selected else T.int32

    @T.prim_func
    def modes(
        logits: T.Tensor((1,), "float32"),
        paths: T.Tensor((1,), "float32"),
        features: T.Tensor((901, 256), "float32"),
        prior: T.Tensor((1,), "float32"),
        inv: T.Tensor((64,), "float32"),
        cls: T.Tensor((objects, 10), "float32"),
        box: T.Tensor((objects, 11), "float32"),
        weights: T.Tensor((6 * 256 * 256,), "float16"),
        params: T.Tensor((6, 768), "float32"),
        wc: T.Tensor((64 * 256,), "float16"),
        bc: T.Tensor((64,), "float32"),
        wr: T.Tensor((64 * 256,), "float16"),
        br: T.Tensor((64,), "float32"),
        first: T.int32,
        limit: limit_type,
        width: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            row_id = T.alloc_local((1,), "int32")
            rows = limit[4] if selected else limit
            values = T.alloc_shared((64, 256), "float32")
            T.annotate_dma_only(weights, wc, wr)
            shared = T.alloc_global((6 * 256 * 256,), "float16", scope="global.vtcm")
            ct = T.alloc_global((64 * 256,), "float16", scope="global.vtcm")
            rt = T.alloc_global((64 * 256,), "float16", scope="global.vtcm")
            head = T.make_tensor_from_addr(T.address_of(ct[0]), (64, 256), "float16", storage_scope="shared.dyn")
            reg = T.make_tensor_from_addr(T.address_of(rt[0]), (64, 256), "float16", storage_scope="shared.dyn")
            a = T.alloc_shared((64, 256), "float16")
            z = T.alloc_shared((64, 256), "float16")
            common = T.alloc_shared((64, 256), "float16")
            out = T.alloc_shared((64, 64), "float16")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_output_layout(z),
                    common: make_hmx_activation_layout(common),
                    out: make_hmx_output_layout(out),
                    head: make_hmx_weight_layout(head, True),
                    reg: make_hmx_weight_layout(reg, True),
                }
            )
            if worker == 0:
                T.dma_copy(weights, shared)
            if worker == 1:
                T.dma_copy(wc, ct)
                T.dma_copy(wr, rt)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(453 * 6 if selected else rows - first, 64 * workers)):
                base = (0 if selected else first) + (i * workers + worker) * 64
                if base < rows:
                    _encode(values, prior, inv, cls, box, base, rows, limit if selected else None)
                    T.copy(values, a)
                    for layer in T.serial(6):
                        w = T.make_tensor_from_addr(
                            T.address_of(shared[layer * 256 * 256]), (256, 256), "float16", storage_scope="shared.dyn"
                        )
                        T.annotate_layout({w: make_hmx_weight_layout(w, True)})
                        if layer == 2 or layer == 4:
                            T.gemm(common, w, z, transpose_B=True, clear_accum=True)
                        else:
                            T.gemm(a, w, z, transpose_B=True, clear_accum=True)
                        if layer == 1:
                            T.copy(z, values)
                            for r in T.serial(64):
                                irow = (base + r) // 6
                                local = T.if_then_else(base + r < rows, irow, 0)
                                row_id[0] = limit[BEGIN + local] if selected else T.if_then_else(rows != 18 and base + r < rows, irow, 900)
                                idx = row_id[0]
                                for j in T.Parallel(256):
                                    values[r, j] = values[r, j] + params[layer, j] + features[idx, j]
                            T.copy(values, common)
                        else:
                            if layer < 4:
                                affine = T.make_tensor_from_addr(params.data, (18, 256), "float32")
                                anchor_layer(z, values, None, affine, 64, 256, layer)
                            else:
                                T.copy(z, values)
                                for r, j in T.Parallel(64, 256):
                                    values[r, j] = T.max(values[r, j] + params[layer, j], T.float32(0))
                            T.copy(values, a)
                        if layer == 3:
                            T.gemm(a, head, out, transpose_B=True, clear_accum=True)
                            if selected:
                                _scatter(logits, out, bc, base, rows, 1, limit, objects)
                            else:
                                prediction(logits, out, bc, base, rows, 1)
                    T.gemm(a, reg, out, transpose_B=True, clear_accum=True)
                    if selected:
                        _scatter(paths, out, br, base, rows, 24, limit, objects)
                    elif width == 24:
                        prediction(paths, out, br, base, rows, 24)
                    else:
                        prediction(paths, out, br, base, rows, 12)

    return modes


def selected_modes(workers):
    return predict_modes(workers, selected=True)


def compact_modes(selected, workers):
    return predict_modes(workers, selected=selected, objects=600)
