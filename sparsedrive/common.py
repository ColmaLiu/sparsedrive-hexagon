"""Tile operations shared by the detection, map and motion heads."""

from contextlib import contextmanager
from contextvars import ContextVar

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.env import current_environment


_exact = ContextVar("exact_attention", default=False)


@contextmanager
def attention_math(*, exact):
    """Scope the arithmetic to graph construction and kernel lowering."""
    token = _exact.set(exact)
    try:
        yield
    finally:
        _exact.reset(token)


def q10_attention(workers):
    return not _exact.get() and workers == 4 and current_environment().get("HEXAGON_DSP_ARCH") == "v73"


@T.macro
def normalize(values, gain, bias, rows: int, width: int):
    """Layer normalization with centered variance and FP32 affine parameters."""
    mean = T.alloc_shared((rows,), "float32")
    square = T.alloc_shared((rows, width), "float32")
    scale = T.alloc_shared((rows,), "float32")
    T.reduce_sum(values, mean, dim=1)
    for i in T.Parallel(rows):
        mean[i] = mean[i] * T.float32(1 / width)
    for i, j in T.Parallel(rows, width):
        values[i, j] = values[i, j] - mean[i]
        square[i, j] = values[i, j] * values[i, j]
    T.reduce_sum(square, scale, dim=1)
    for i in T.Parallel(rows):
        scale[i] = T.rsqrt(scale[i] * T.float32(1 / width) + T.float32(1e-5))
    for i, j in T.Parallel(rows, width):
        values[i, j] = values[i, j] * scale[i] * gain[j] + bias[j]


@T.macro
def masked_softmax(scores, mask, inverse, rows: int, width: int, depth: int, valid, keys, mask_start: int = -1, q10: bool = False):
    """Motion masks by key count. Other heads apply the reciprocal after the value product."""
    if mask is None and mask_start != -2:
        values = T.alloc_shared((rows, width), "float32")
        peak = T.alloc_shared((rows,), "float32")
        mass = T.alloc_shared((rows,), "float32")
        T.copy(scores, values)
        for i, j in T.Parallel(rows, width):
            values[i, j] = T.if_then_else(j < keys, values[i, j] * T.float32(depth**-0.5), T.float32(-1e30))
        T.reduce_max(values, peak, dim=1)
        if q10:
            # Keep both reductions and the shift in float. Round only the
            # base-two argument and probability before summing the mass.
            z = T.alloc_shared((rows, width), "float16")
            for i, j in T.Parallel(rows, width):
                z[i, j] = T.Cast("float16", (values[i, j] - peak[i]) * T.float32(1.4426950408889634))
            for i, j in T.Parallel(rows, width):
                z[i, j] = T.exp2(z[i, j])
            T.copy(z, values)
        else:
            for i, j in T.Parallel(rows, width):
                values[i, j] = T.exp(values[i, j] - peak[i])
        T.reduce_sum(values, mass, dim=1)
        for i in T.Parallel(rows):
            mass[i] = T.float32(1) / mass[i]
        for i, j in T.Parallel(rows, width):
            values[i, j] = values[i, j] * mass[i]
        T.copy(values, scores)
    else:
        # The value product consumes the unnormalized half probabilities.
        # Apply the reciprocal mass to its FP32 result before merging heads.
        peak = T.alloc_shared((rows,), "float32")
        peak_half = T.alloc_shared((rows,), "float16")
        mass = T.alloc_shared((rows,), "float32")
        if mask_start >= 0:
            # Detection reduces in HMX layout even when masking every panel.
            # The default line path keeps logits in row-major order.
            edge = T.alloc_shared((rows, width - mask_start), "float16")
            T.copy(scores[:, mask_start:], edge)
            for i, j in T.Parallel(rows, width - mask_start):
                edge[i, j] = T.if_then_else(mask[mask_start + j] < 0, T.float16(-65504), edge[i, j])
            T.copy(edge, scores[:, mask_start:])
            logits = scores
        else:
            logits = T.alloc_shared((rows, width), "float16")
            T.copy(scores, logits)
            if mask is None:
                for i, j in T.Parallel(rows, width):
                    logits[i, j] = T.if_then_else(j < keys, logits[i, j], T.float16(-65504))
            else:
                for i, j in T.Parallel(rows, width):
                    logits[i, j] = T.if_then_else(mask[j] < 0, T.float16(-65504), logits[i, j])
        T.reduce_max(logits, peak, dim=1)
        for i in T.Parallel(rows):
            peak_half[i] = T.Cast("float16", peak[i])
        for i, j in T.Parallel(rows, width):
            logits[i, j] = T.exp2((logits[i, j] - peak_half[i]) * T.float16(1.4426950408889634 / depth**0.5))
        T.reduce_sum(logits, mass, dim=1)
        for i in T.Parallel(rows):
            inverse[i] = T.if_then_else(i < valid, T.float32(1) / mass[i], T.float32(0))
        if mask_start < 0:
            T.copy(logits, scores)


@T.macro
def position_scale(values, scale, rows: int, width: int):
    """Bound the position projection across time gaps by an exact power of two."""
    for i in T.serial(rows):
        scale[i] = T.float32(1)
        for j in T.serial(width):
            while T.abs(values[i, j]) > T.float32(1024) * scale[i] and scale[i] < T.float32(2.0**110):
                scale[i] = scale[i] * T.float32(2)


@T.macro
def _sink(scores, order, root, limit):
    # A max heap, with lower indices winning ties.
    pos = T.alloc_local((1,), "int32")
    child = T.alloc_local((1,), "int32")
    item = T.alloc_local((1,), "int32")
    item[0] = order[root]
    pos[0] = root
    child[0] = 2 * root + 1
    while child[0] < limit:
        if child[0] + 1 < limit:
            left = order[child[0]]
            right = order[child[0] + 1]
            if scores[right] > scores[left] or (scores[right] == scores[left] and right < left):
                child[0] += 1
        best = order[child[0]]
        if scores[best] > scores[item[0]] or (scores[best] == scores[item[0]] and best < item[0]):
            order[pos[0]] = best
            pos[0] = child[0]
            child[0] = 2 * pos[0] + 1
        else:
            child[0] = limit
    order[pos[0]] = item[0]


@T.macro
def top(scores, order, indices, n, keep):
    """Write the first keep indices in stable descending score order."""
    for i in T.serial(n):
        order[i] = i
    for i in T.serial(n // 2):
        _sink(scores, order, n // 2 - 1 - i, n)
    for j in T.serial(keep):
        indices[j] = order[0]
        order[0] = order[n - 1 - j]
        _sink(scores, order, 0, n - 1 - j)


@T.macro
def _digit(scores, src, dst, hist, size: int, shift: int):
    for j in T.serial(256):
        hist[j] = 0
    for i in T.serial(size):
        digit = (T.reinterpret(scores[i], "int32") >> shift) & 255
        hist[digit] += 1
    end = T.alloc_local((1,), "int32")
    end[0] = 0
    for j in T.serial(256):
        count = hist[255 - j]
        hist[255 - j] = end[0]
        end[0] += count
    for i in T.serial(size):
        row = src[i]
        digit = (T.reinterpret(scores[row], "int32") >> shift) & 255
        dst[hist[digit]] = row
        hist[digit] += 1


@T.macro
def top_probabilities(scores, order, indices, n: int, keep: int):
    # The scores are nonnegative sigmoid outputs or products. Their FP32
    # bit patterns sort in numerical order. Each byte pass is stable, so
    # equal scores retain the original row order, including saturation ties.
    tmp = T.alloc_local((n,), "int32")
    hist = T.alloc_local((256,), "int32")
    for i in T.serial(n):
        order[i] = i
    _digit(scores, order, tmp, hist, n, 0)
    _digit(scores, tmp, order, hist, n, 8)
    _digit(scores, order, tmp, hist, n, 16)
    _digit(scores, tmp, order, hist, n, 24)
    for i in T.serial(keep):
        indices[i] = order[i]
    if keep < n:
        # Match the heap root used to detect the full-motion fallback.
        order[0] = order[keep]


@T.macro
def anchor_input(a, scale, x, base, rows, m: int, width: int, start, size, skip_unit_scale: bool = False):
    """Extract one box field into the first channels of a zero-padded tile."""
    values = T.alloc_shared((m, width), "float32")
    T.clear(values)
    for i in T.serial(m):
        if base + i < rows:
            for j in T.serial(size):
                values[i, j] = x[base + i, start + j]
    if width == 128:
        # Only the center receives a translation across a time gap.
        position_scale(values, scale, m, 3)
        for i in T.serial(m):
            if not skip_unit_scale or scale[i] > T.float32(1):
                for j in T.serial(3):
                    values[i, j] = values[i, j] / scale[i]
    T.copy(values, a)


@T.macro
def anchor_layer(z, values, scale, params, m: int, width: int, layer):
    """Restore the first product's magnitude before its affine transform."""
    T.copy(z, values)
    if scale is not None and width >= 128:  # noqa: SIM102 - specialize the scale buffer before the layer guard
        if layer == 0:
            for i, j in T.Parallel(m, width):
                values[i, j] = values[i, j] * scale[i]
    for i, j in T.Parallel(m, width):
        values[i, j] = T.max(values[i, j] + params[3 * layer, j], T.float32(0))
    gain = T.make_tensor_from_addr(T.address_of(params[3 * layer + 1, 0]), (width,), "float32")
    bias = T.make_tensor_from_addr(T.address_of(params[3 * layer + 2, 0]), (width,), "float32")
    normalize(values, gain, bias, m, width)


@T.macro
def prediction(out, result, bias, base, rows, width):
    """Remove the padded channels of a prediction head and add its bias."""
    m = result.shape[0]
    values = T.alloc_shared((m, 64), "float32")
    dst = T.make_tensor_from_addr(out.data, (rows, width))
    T.copy(result, values)
    # A row can hold a full HVX vector even when its runtime width has a tail.
    for i in T.serial(m):
        if base + i < rows:
            if width >= 32:
                for j in T.Parallel(32):
                    dst[base + i, j] = values[i, j] + bias[j]
                for j in T.Parallel(width - 32):
                    dst[base + i, 32 + j] = values[i, 32 + j] + bias[32 + j]
            else:
                for j in T.Parallel(width):
                    dst[base + i, j] = values[i, j] + bias[j]


def detection_stripe(rows, workers):
    # Prefixes start on a 32-row boundary. The suffix owns the tail.
    return workers == 4 and rows in (448, 452, 512, 388, 600, 256, 344, 288, 312, 320, 280)
