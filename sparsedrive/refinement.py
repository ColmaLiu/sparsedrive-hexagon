"""Tiled prediction branches for boxes, lines, motion and planning."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_weight_layout, make_hmx_activation_layout, make_hmx_output_layout

from .common import anchor_layer, detection_stripe, normalize, position_scale, prediction, top
from .detection_rows import SLOTS, compact_objects
from .dense import anchor_field, feed_forward_stage


@T.macro
def _advance(a, values, params, layer, apply_norm):
    m = values.shape[0]
    for i, j in T.Parallel(m, 256):
        values[i, j] = T.max(values[i, j] + params[layer, j], T.float32(0))
    if apply_norm:
        gain = T.alloc_shared((256,), "float32")
        bias = T.alloc_shared((256,), "float32")
        T.copy(params[layer, 256:512], gain)
        T.copy(params[layer, 512:768], bias)
        normalize(values, gain, bias, m, 256)
    T.copy(values, a)


@T.macro
def _box_output(updated, result, bias, anchor, scale, pose, base):
    m = result.shape[0]
    values = T.alloc_shared((m, 64), "float32")
    T.copy(result, values)
    _apply_box(updated, values, bias, anchor, scale, pose, base)


@T.macro
def _apply_box(updated, values, bias, anchor, scale, pose, base):
    m = values.shape[0]
    for i in T.serial(m):
        if base + i < anchor.shape[0]:
            # Only velocity channels are divided by elapsed time.
            for j in T.unroll(11):
                delta = (values[i, j] + bias[j]) * scale[j]
                updated[i, j] = anchor[base + i, j] + T.if_then_else(j >= 8, delta / pose[17], delta)


@T.macro
def _line_output(updated, result, bias, anchor, scale, base):
    values = T.alloc_shared((32, 64), "float32")
    T.copy(result, values)
    for i in T.serial(32):
        if base + i < anchor.shape[0]:
            for j in T.Parallel(32):
                values[i, j] = values[i, j] + bias[j]
            for j in T.Parallel(8):
                values[i, j + 32] = values[i, j + 32] + bias[j + 32]
            for j in T.serial(40):
                updated[i, j] = anchor[base + i, j] + values[i, j] * scale[j]


@T.macro
def _packed_field(updated, dst, weights, affine, scale, base, start, size, width, offset, panel):
    # Each field contributes four square panels and twelve affine vectors.
    w = T.make_tensor_from_addr(T.address_of(weights[panel]), (4 * width * width,), "float16", storage_scope="shared.dyn")
    params = T.make_tensor_from_addr(T.address_of(affine[12 * offset]), (12, width), "float32")
    anchor_field(updated, dst, w, params, scale, 0, base, dst.shape[0], start, size, width, offset)


@T.macro
def _box_position(updated, dst, weights, affine, base):
    scale = T.alloc_shared((32,), "float32")
    _packed_field(updated, dst, weights, affine, scale, base, 0, 3, 128, 0, 0)
    _packed_field(updated, dst, weights, affine, scale, base, 3, 3, 32, 128, 65536)
    _packed_field(updated, dst, weights, affine, scale, base, 6, 2, 32, 160, 69632)
    _packed_field(updated, dst, weights, affine, scale, base, 8, 3, 64, 192, 73728)


@T.macro
def _line_position(updated, dst, weights, affine, base, z, values):
    b0 = T.make_tensor_from_addr(T.address_of(weights[0]), (256, 128), "float16", storage_scope="shared.dyn")
    b1 = T.make_tensor_from_addr(T.address_of(weights[32768]), (256, 256), "float16", storage_scope="shared.dyn")
    params = T.make_tensor_from_addr(T.address_of(affine[0]), (6, 256), "float32")
    a = T.alloc_shared((32, 128), "float16")
    c = T.alloc_shared((32, 256), "float16")
    T.annotate_layout(
        {
            a: make_hmx_activation_layout(a),
            b0: make_hmx_weight_layout(b0, True),
            b1: make_hmx_weight_layout(b1, True),
            c: make_hmx_output_layout(c),
        }
    )
    source = T.alloc_shared((32, 128), "float32")
    peak = T.alloc_shared((32, 1), "float32")
    scales = T.alloc_shared((32,), "float32")
    T.clear(source)
    for r in T.serial(32):
        for j in T.serial(40):
            source[r, j] = updated[r, j]
    T.reduce_absmax(source, peak, dim=1)
    position_scale(peak, scales, 32, 1)
    for r in T.serial(32):
        if scales[r] > T.float32(1):
            for j in T.Parallel(128):
                source[r, j] = source[r, j] / scales[r]
    T.copy(source, a)
    T.gemm(a, b0, c, transpose_B=True, clear_accum=True)
    anchor_layer(c, values, scales, params, 32, 256, 0)
    T.copy(values, z)
    T.gemm(z, b1, c, transpose_B=True, clear_accum=True)
    anchor_layer(c, values, None, params, 32, 256, 1)
    for r in T.serial(T.min(32, dst.shape[0] - base)):
        for j in T.Parallel(256):
            dst[base + r, j] = values[r, j]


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
                        T.copy(z, values)
                        _advance(a, values, params, layer, (layer + 1) % depth == 0 if norm else False)
                    T.gemm(a, head, c, transpose_B=True, clear_accum=True)
                    prediction(out, c, bias, r, rows, width)

    return predict


@T.macro
def _compact_lines(worker, scores, features, anchors, positions, y, out, dst, slots, keep: int = 64):
    # Reduction and gather stay inside the scored update. Rank by maximum
    # raw logit, then restore slot order for downstream ties and history.
    ids = T.alloc_global((keep,), "int32", scope="global.vtcm")
    T.sync_grid()
    if worker == 0:
        values = T.alloc_local((100,), "float32")
        order = T.alloc_local((100,), "int32")
        chosen = T.alloc_local((keep,), "int32")
        for i in T.serial(100):
            values[i] = T.max(scores[i, 0], T.max(scores[i, 1], scores[i, 2]))
        top(values, order, chosen, 100, keep)
        T.clear(order)
        for i in T.serial(keep):
            order[chosen[i]] = 1
        count = T.alloc_local((1,), "int32")
        count[0] = 0
        for i in T.serial(100):
            if order[i] != 0:
                ids[count[0]] = i
                slots[count[0]] = T.Cast("float32", i)
                count[0] += 1
    T.sync_grid()
    for i in T.serial(keep // 4):
        r = worker * (keep // 4) + i
        src = ids[r]
        for j in T.Parallel(256):
            y[r, j] = features[src, j]
            dst[r, j] = positions[src, j]
        for j in T.serial(40):
            out[r, j] = anchors[src, j]


def select_lines(workers):
    """Map update 2, including the 100 to 64 line cut."""
    return fused_update(100, 2, workers, select=True)


def select_eighty(workers):
    return fused_update(100, 2, workers, select=True, map_rows=80)


def select_objects(workers):
    """Score and compact detection rows at update three."""
    return fused_update(900, 2, workers, select=True)


def fused_update(rows, branches, workers, *, select=False, map_rows=64):
    """Reuse each 32-row stripe through the feed-forward, refinement and position heads."""
    det = rows not in (64, 80, 100)
    if det and rows != 900 and not detection_stripe(rows, workers) or not det and branches == 3:
        raise ValueError("Expected detection queries or map lines")
    if select and (rows, branches, workers) not in ((100, 2, 4), (900, 2, 4)):
        raise ValueError("Selection needs a scored full board update")
    kept = (600 if det else map_rows) if select else rows
    width, classes = (11, 10) if det else (40, 3)
    packed, params_size = (90112, 3072) if det else (98304, 1536)
    if branches not in (1, 2, 3):
        raise ValueError("Expected one to three prediction branches")
    layers = 2 + 2 * branches
    m = 32

    @T.macro
    def finish(main, base, a, values, args):
        out, cls, quality, pos, anchor, shared, params, heads, box_bias, scale, pose, dst, encoder, affine = args
        # Only the compact coordinates use scalar storage. Pad the last
        # stripe before feeding all 32 rows to the position encoder.
        updated = T.alloc_local((m, width), "float32")
        if base + m > rows:
            T.clear(updated)
        result = T.alloc_shared((m, 64), "float16")
        T.annotate_layout({result: make_hmx_output_layout(result)})
        for branch in T.serial(branches):
            # Classification uses the feature alone. Regression and
            # quality also use the positional embedding.
            if base + m > rows:
                T.clear(values)
            for row in T.serial(T.min(m, rows - base)):
                for col in T.Parallel(256):
                    values[row, col] = main[row, col] + T.if_then_else(branch == 1, T.float32(0), pos[base + row, col])
            T.copy(values, a)
            for j in T.serial(T.if_then_else(branch == 0, 4, 2)):
                index = T.if_then_else(branch == 0, 0, 2 + branch * 2) + j
                w = T.make_tensor_from_addr(T.address_of(shared[index * 256 * 256]), (256, 256), "float16", storage_scope="shared.dyn")
                T.annotate_layout({w: make_hmx_weight_layout(w, True)})
                T.gemm(a, w, values, transpose_B=True, clear_accum=True)
                _advance(a, values, params, index, branch != 0 or j % 2 == 1)
            head = T.make_tensor_from_addr(T.address_of(heads[branch * 64 * 256]), (64, 256), "float16", storage_scope="shared.dyn")
            T.annotate_layout({head: make_hmx_weight_layout(head, True)})
            T.gemm(a, head, result, transpose_B=True, clear_accum=True)
            head_bias = T.make_tensor_from_addr(T.address_of(box_bias[branch, 0]), (64,), "float32")
            if det and workers == 4:
                # Boxes, classes and quality use at most eleven channels.
                # Unpack one full tile to the stack for the scalar reads.
                compact = T.alloc_local((m, 32), "float32")
                T.copy(result[:, :32], compact)
                if branch == 0:
                    _apply_box(updated, compact, head_bias, anchor, scale, pose, base)
                else:
                    for i in T.serial(T.min(m, rows - base)):
                        if branch == 1:
                            for j in T.serial(classes):
                                cls[base + i, j] = compact[i, j] + head_bias[j]
                        else:
                            for j in T.serial(2):
                                quality[base + i, j] = compact[i, j] + head_bias[j]
            elif branch == 0:
                if det:
                    _box_output(updated, result, head_bias, anchor, scale, pose, base)
                else:
                    _line_output(updated, result, head_bias, anchor, scale, base)
            elif branch == 1:
                prediction(cls, result, head_bias, base, rows, classes)
            else:
                prediction(quality, result, head_bias, base, rows, 2)
        for i in T.serial(T.min(m, rows - base)):
            for j in T.serial(width):
                out[base + i, j] = updated[i, j]
        if det:
            _box_position(updated, dst, encoder, affine, base)
        else:
            _line_position(updated, dst, encoder, affine, base, a, values)

    stage = feed_forward_stage(512, workers, finish=finish, m=m)

    @T.prim_func
    def update(
        y: T.Tensor((kept, 256), "float32"),
        x: T.Tensor((rows, 256), "float32"),
        res: T.Tensor((rows, 256), "float32"),
        gamma: T.Tensor((512,), "float32"),
        beta: T.Tensor((512,), "float32"),
        hidden: T.Tensor((512 * 1024,), "float16"),
        bias: T.Tensor((1024,), "float32"),
        output: T.Tensor((1024 * 256,), "float16"),
        identity: T.Tensor((512 * 256,), "float16"),
        proj: T.Tensor((256 * 256,), "float16"),
        biases: T.Tensor((5, 256), "float32"),
        out: T.Tensor((kept, width), "float32"),
        cls: T.Tensor((rows, classes), "float32"),
        quality: T.Tensor((SLOTS // 2 if det and select else rows, 2), "float32"),
        pos: T.Tensor((rows, 256), "float32"),
        anchor: T.Tensor((rows, width), "float32"),
        weights: T.Tensor((layers * 256 * 256,), "float16"),
        params: T.Tensor((layers, 768), "float32"),
        last: T.Tensor((branches * 64 * 256,), "float16"),
        box_bias: T.Tensor((branches, 64), "float32"),
        scale: T.Tensor((width,), "float32"),
        pose: T.Tensor((32,), "float32"),
        dst: T.Tensor((kept, 256), "float32"),
        embed: T.Tensor((packed,), "float16"),
        affine: T.Tensor((params_size,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(hidden, output, identity, proj, weights, last, embed)
            encoder = T.alloc_global((packed,), "float16", scope="global.vtcm")
            out_bias = T.make_tensor_from_addr(T.address_of(biases[0, 0]), (256,), "float32")
            id_bias = T.make_tensor_from_addr(T.address_of(biases[1, 0]), (256,), "float32")
            post_g = T.make_tensor_from_addr(T.address_of(biases[2, 0]), (256,), "float32")
            post_b = T.make_tensor_from_addr(T.address_of(biases[3, 0]), (256,), "float32")
            proj_b = T.make_tensor_from_addr(T.address_of(biases[4, 0]), (256,), "float32")
            shared = T.alloc_global((layers * 256 * 256,), "float16", scope="global.vtcm")
            heads = T.alloc_global((branches * 64 * 256,), "float16", scope="global.vtcm")
            if select:
                features = T.alloc_global((rows, 256), "float32", scope="global.vtcm")
                anchors = T.alloc_global((rows, width), "float32", scope="global.vtcm")
                positions = T.alloc_global((rows, 256), "float32", scope="global.vtcm")
                scores = T.alloc_global((rows, classes), "float32", scope="global.vtcm")
            else:
                features = y
                anchors = out
                positions = dst
                scores = cls
            stage(
                worker,
                0,
                features,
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
                weights,
                shared,
                last,
                heads,
                embed,
                encoder,
                (anchors, scores, quality, pos, anchor, shared, params, heads, box_bias, scale, pose, positions, encoder, affine),
            )
            if select and det:
                slots = T.make_tensor_from_addr(quality.data, (SLOTS,), "float32")
                compact_objects(worker, scores, features, anchors, positions, y, out, dst, slots)
            elif select:
                # The map branch has no box quality. Its slot carries the
                # original indices used for temporal attention and caching.
                slots = T.make_tensor_from_addr(quality.data, (map_rows,), "float32")
                _compact_lines(worker, scores, features, anchors, positions, y, out, dst, slots, map_rows)

    return update
