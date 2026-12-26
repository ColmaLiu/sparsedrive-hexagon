"""Tiled prediction branches for boxes, lines, motion and planning."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout, make_hmx_activation_layout, make_hmx_output_layout

from .common import normalize, prediction
from .dense import feed_forward_stage


@T.macro
def _advance(a, z, values, params, layer, apply_norm):
    T.copy(z, values)
    for i, j in T.Parallel(64, 256):
        values[i, j] = T.max(values[i, j] + params[layer, j], T.float32(0))
    if apply_norm:
        gain = T.alloc_shared((256,), "float32")
        bias = T.alloc_shared((256,), "float32")
        T.copy(params[layer, 256:512], gain)
        T.copy(params[layer, 512:768], bias)
        normalize(values, gain, bias, 64, 256)
    T.copy(values, a)


@T.macro
def _box_output(out, result, bias, anchor, scale, pose, base):
    values = T.alloc_shared((64, 64), "float32")
    T.copy(result, values)
    # Only velocity channels are divided by the elapsed time.
    for i, j in T.Parallel(64, 11):
        if base + i < 900:
            delta = (values[i, j] + bias[j]) * scale[j]
            out[base + i, j] = anchor[base + i, j] + T.if_then_else(j >= 8, delta / pose[17], delta)


def predict_branch(depth, norm, workers):
    if depth not in (1, 2):
        raise ValueError("Expected one or two layers before each norm")
    h = 2 * depth

    @T.prim_func
    def predict(
        out: T.Tensor((1,), "float32"),
        x: T.Tensor((1,), "float32"),
        weights: T.Tensor((h * 256 * 256,), "float16"),
        params: T.Tensor((h, 768), "float32"),
        output: T.Tensor((64 * 256,), "float16"),
        bias: T.Tensor((64,), "float32"),
        rows: T.int32,
        width: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(weights, output)
            features = T.make_tensor_from_addr(x.data, (rows, 256))
            values = T.alloc_shared((64, 256), "float32")
            shared = T.alloc_global((h * 256 * 256,), "float16", scope="global.vtcm")
            last = T.alloc_global((64 * 256,), "float16", scope="global.vtcm")
            a = T.alloc_shared((64, 256), "float16")
            z = T.alloc_shared((64, 256), "float16")
            c = T.alloc_shared((64, 64), "float16")
            head = T.make_tensor_from_addr(T.address_of(last[0]), (64, 256), "float16", storage_scope="shared.dyn")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    z: make_hmx_output_layout(z),
                    c: make_hmx_output_layout(c),
                    head: make_hmx_weight_layout(head, True),
                }
            )
            if worker == 0:
                T.dma_copy(weights, shared)
            if worker == 1:
                T.dma_copy(output, last)
            T.dma_wait()
            T.sync_grid()
            for i in T.serial(T.ceildiv(rows, 64 * workers)):
                r = (i * workers + worker) * 64
                if r < rows:
                    for row, col in T.Parallel(64, 256):
                        values[row, col] = T.if_then_else(r + row < rows, features[r + row, col], T.float32(0))
                    T.copy(values, a)
                    for layer in T.serial(h):
                        w = T.make_tensor_from_addr(
                            T.address_of(shared[layer * 256 * 256]), (256, 256), "float16", storage_scope="shared.dyn"
                        )
                        T.annotate_layout({w: make_hmx_weight_layout(w, True)})
                        T.gemm(a, w, z, transpose_B=True, clear_accum=True)
                        _advance(a, z, values, params, layer, (layer + 1) % depth == 0 if norm else False)
                    T.gemm(a, head, c, transpose_B=True, clear_accum=True)
                    prediction(out, c, bias, r, rows, width)

    return predict


def fused_boxes(branches, workers):
    """Fetch box weights during the FFN, then refine the resulting features."""
    if branches not in (1, 2, 3):
        raise ValueError("Expected one to three box branches")
    layers = 2 + 2 * branches

    stage = feed_forward_stage(512, workers, prefetch=True)

    @T.prim_func
    def boxes(
        y: T.Tensor((900, 256), "float32"),
        x: T.Tensor((900, 256), "float32"),
        res: T.Tensor((900, 256), "float32"),
        gamma: T.Tensor((512,), "float32"),
        beta: T.Tensor((512,), "float32"),
        hidden: T.Tensor((512 * 1024,), "float16"),
        bias: T.Tensor((1024,), "float32"),
        output: T.Tensor((1024 * 256,), "float16"),
        out_bias: T.Tensor((256,), "float32"),
        identity: T.Tensor((512 * 256,), "float16"),
        id_bias: T.Tensor((256,), "float32"),
        post_g: T.Tensor((256,), "float32"),
        post_b: T.Tensor((256,), "float32"),
        proj: T.Tensor((256 * 256,), "float16"),
        proj_b: T.Tensor((256,), "float32"),
        out: T.Tensor((900, 11), "float32"),
        cls: T.Tensor((900, 10), "float32"),
        quality: T.Tensor((900, 2), "float32"),
        pos: T.Tensor((900, 256), "float32"),
        anchor: T.Tensor((900, 11), "float32"),
        weights: T.Tensor((layers * 256 * 256,), "float16"),
        params: T.Tensor((layers, 768), "float32"),
        last: T.Tensor((branches * 64 * 256,), "float16"),
        box_bias: T.Tensor((branches, 64), "float32"),
        scale: T.Tensor((11,), "float32"),
        pose: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(hidden, output, identity, proj, weights, last)
            shared = T.alloc_global((layers * 256 * 256,), "float16", scope="global.vtcm")
            heads = T.alloc_global((branches * 64 * 256,), "float16", scope="global.vtcm")
            stage(
                worker,
                0,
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
                900,
                proj,
                proj_b,
                weights,
                shared,
                last,
                heads,
            )
            T.dma_wait()
            T.sync_grid()
            a = T.alloc_shared((64, 256), "float16")
            z = T.alloc_shared((64, 256), "float16")
            values = T.alloc_shared((64, 256), "float32")
            result = T.alloc_shared((64, 64), "float16")
            T.annotate_layout({a: make_hmx_activation_layout(a), z: make_hmx_output_layout(z), result: make_hmx_output_layout(result)})
            for i in T.serial(T.ceildiv(900, 64 * workers)):
                base = (i * workers + worker) * 64
                if base < 900:
                    for branch in T.serial(branches):
                        # Classification uses the feature alone. Regression and
                        # quality also use the positional embedding.
                        for row, col in T.Parallel(64, 256):
                            if base + row < 900:
                                values[row, col] = y[base + row, col] + T.if_then_else(branch == 1, T.float32(0), pos[base + row, col])
                            else:
                                values[row, col] = T.float32(0)
                        T.copy(values, a)
                        for j in T.serial(T.if_then_else(branch == 0, 4, 2)):
                            index = T.if_then_else(branch == 0, 0, 2 + branch * 2) + j
                            w = T.make_tensor_from_addr(
                                T.address_of(shared[index * 256 * 256]), (256, 256), "float16", storage_scope="shared.dyn"
                            )
                            T.annotate_layout({w: make_hmx_weight_layout(w, True)})
                            T.gemm(a, w, z, transpose_B=True, clear_accum=True)
                            _advance(a, z, values, params, index, branch != 0 or j % 2 == 1)
                        head = T.make_tensor_from_addr(
                            T.address_of(heads[branch * 64 * 256]), (64, 256), "float16", storage_scope="shared.dyn"
                        )
                        T.annotate_layout({head: make_hmx_weight_layout(head, True)})
                        T.gemm(a, head, result, transpose_B=True, clear_accum=True)
                        head_bias = T.make_tensor_from_addr(T.address_of(box_bias[branch, 0]), (64,), "float32")
                        if branch == 0:
                            _box_output(out, result, head_bias, anchor, scale, pose, base)
                        elif branch == 1:
                            prediction(cls, result, head_bias, base, 900, 10)
                        else:
                            prediction(quality, result, head_bias, base, 900, 2)

    return boxes
