"""Column parameters for saturated HMX stores and signed shortcut sums."""

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout


def direct_coefficients(scale, bias, skip=0):
    """Encode a multiplier and a bias in accumulator units for each output."""
    scale = np.asarray(scale, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    if not np.all((scale >= 2.0**-18) & (scale < 1)) or not np.isfinite(bias).all():
        raise ValueError("Unrepresentable HMX scale or bias")
    exponent = np.floor(np.log2(scale)).astype(np.int64)
    if skip:
        shift = np.maximum(0, -exponent - 6)
        gain = np.rint(np.ldexp(scale, shift + 20)).clip(0, 32767).astype("<i2")
        factor = round(skip * 8192)
        if not 0 < factor < 32768 or (scale > 1 / 32).any():
            raise ValueError("Unrepresentable shortcut ratio")
        # Add 32768 so both byte planes are unsigned. Undo the offset with
        # one XOR before applying the remaining halfword multiplier.
        offset = np.rint(bias / scale + (32768.5 * (1 << shift)))
        word = (24 - shift) << 10
        params = (word, offset, word - (8 << 10), offset)
        tail = np.repeat(gain, 2).tobytes() + np.array([factor], "<i4").tobytes() + bytes(2044)
    else:
        word = ((exponent + 24) << 10) + np.rint((np.ldexp(scale, -exponent) - 1) * 1024).astype(np.int64)
        actual = np.ldexp(1 + (word & 1023) / 1024.0, (word >> 10) - 24)
        # The converter truncates to four fractional bits before multiplication.
        offset = np.rint((bias + 0.5) / actual)
        zeros = np.zeros_like(word)
        params = (word, offset, zeros, zeros)
        tail = b""
    if np.max(np.abs(offset)) >= 2**30:
        raise ValueError("HMX bias too large for this convolution")
    return np.stack(params).reshape(4, -1, 32).transpose(1, 0, 2).astype("<i4").tobytes() + tail


def direct_data(weight, bias, src, dst, other=None):
    sx, zx = src
    sy, zy = dst
    skip, zs = (other[0] / sy, other[1]) if other else (0, 0)
    n = len(bias)
    data = weight.transpose(0, 2, 3, 1).reshape(n, -1)
    if data.shape[1] % 32:
        data = np.pad(data, ((0, 0), (0, -data.shape[1] % 32)))
    # A few folded BatchNorm channels have effectively zero gain. Bound
    # their accumulator bias by imposing a minimum weight step.
    sw = np.maximum(np.abs(data).max(1).astype("d") / 127, sy / sx * 2.0**-18)
    codes = np.rint(data / sw[:, None]).astype(np.int8)
    scale = np.maximum(sw * (sx / sy), 2.0**-18)
    offset = bias.astype("d") / sy + zy - skip * zs - codes.sum(1) * zx * scale
    panel = codes.reshape(n // 64, 2, 32, -1, 8, 4).transpose(0, 3, 1, 4, 2, 5)
    return panel.tobytes() + direct_coefficients(scale, offset, skip)


@T.macro
def project_rows(q, src, xoff, weights, offset, n, k):
    """Convolve 64 sites and apply one fixed-point scale per output channel."""
    x = T.make_tensor_from_addr(T.address_of(src[xoff]), (64, k), "uint8", storage_scope="shared.dyn")
    w = T.make_tensor_from_addr(T.address_of(weights[offset]), (n, k), "int8", storage_scope="shared.dyn")
    coeff = T.make_tensor_from_addr(T.address_of(weights[offset + n * k]), (n // 32, 4, 32), "int32", storage_scope="shared.dyn")
    T.annotate_layout({x: make_hmx_activation_layout(x), w: make_hvx_panel_layout(w, paired=True)})
    acc = T.alloc_shared((64, n), "int32")
    T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
    requantize(q, acc, coeff, n)


@T.macro
def requantize(q, acc, coeff, n):
    for i, j in T.Parallel(64, n):
        word = coeff[j // 32, 0, j % 32]
        biased = acc[i, j] + coeff[j // 32, 1, j % 32]
        shift = T.clamp(24 - (word >> 10), 0, 18)
        # Keep four fractional bits. Even at the smallest scale the two
        # caps are above the point where the byte result saturates.
        shifted = (T.clamp(biased, 0, 1 << 26) << 4) >> shift
        scaled = (T.min(4096, shifted) * (1024 + (word & 1023))) >> 14
        q[i, j] = T.Cast("uint8", T.min(255, scaled))


@T.macro
def project(dst, tile, src, xoff, weights, offset, n, k):
    y = T.make_tensor_from_addr(T.address_of(dst[tile * 64 * n]), (64, n), "uint8", storage_scope="shared.dyn")
    T.annotate_layout({y: make_hmx_activation_layout(y)})
    q = T.alloc_shared((64, n), "uint8")
    project_rows(q, src, xoff, weights, offset, n, k)
    T.copy(q, y)


@T.macro
def _add_channels(dst, tile, src, xoff, weights, offset, n, k):
    """Combine a signed convolution with a byte shortcut at five fractional bits."""
    x = T.make_tensor_from_addr(T.address_of(src[xoff]), (64, k), "uint8", storage_scope="shared.dyn")
    w = T.make_tensor_from_addr(T.address_of(weights[offset]), (n, k), "int8", storage_scope="shared.dyn")
    coeff = T.make_tensor_from_addr(T.address_of(weights[offset + n * k]), (n // 32, 4, 32), "int32", storage_scope="shared.dyn")
    gains = T.make_tensor_from_addr(T.address_of(weights[offset + n * (k + 16)]), (n,), "int32", storage_scope="shared.dyn")
    factor = T.make_tensor_from_addr(T.address_of(weights[offset + n * (k + 20)]), (1,), "int32", storage_scope="shared.dyn")
    y = T.make_tensor_from_addr(T.address_of(dst[tile * 64 * n]), (64, n), "uint8", storage_scope="shared.dyn")
    T.annotate_layout({x: make_hmx_activation_layout(x), w: make_hvx_panel_layout(w, paired=True), y: make_hmx_activation_layout(y)})
    acc = T.alloc_shared((64, n), "int32")
    q = T.alloc_shared((64, n), "uint8")
    other = T.alloc_shared((64, n), "uint8")
    T.copy(y, other)
    T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
    for i, j in T.Parallel(64, n):
        shift = T.clamp(24 - (coeff[j // 32, 0, j % 32] >> 10), 0, 12)
        shifted = (acc[i, j] + coeff[j // 32, 1, j % 32]) >> shift
        # The low byte wraps. The high byte saturates before recentering.
        value = (shifted & 255) + (T.clamp(shifted >> 8, 0, 255) << 8) - 32768
        first = (value * (gains[j] & 32767) + 16384) >> 15
        second = (T.Cast("int32", other[i, j]) * (factor[0] & 32767) + 128) >> 8
        q[i, j] = T.Cast("uint8", T.clamp((first + second + 16) >> 5, 0, 255))
    T.copy(q, y)


@T.macro
def shortcut(dst, tile, src, xoff, weights, offset, n, k, parts):
    """Ratios too large for signed halfword coefficients use int32 throughout."""
    if weights[offset + n * (k + 20)] != 0 or weights[offset + n * (k + 20) + 1] != 0:
        _add_channels(dst, tile, src, xoff, weights, offset, n, k)
    else:
        # Split the widest layer, retaining the full coefficient pitch.
        x = T.make_tensor_from_addr(T.address_of(src[xoff]), (64, k), "uint8", storage_scope="shared.dyn")
        coeff = T.make_tensor_from_addr(T.address_of(weights[offset + n * k]), (4, n), "int32", storage_scope="shared.dyn")
        T.annotate_layout({x: make_hmx_activation_layout(x)})
        for part in T.serial(parts):
            w = T.make_tensor_from_addr(
                T.address_of(weights[offset + part * (n // parts) * k]), (n // parts, k), "int8", storage_scope="shared.dyn"
            )
            y = T.make_tensor_from_addr(
                T.address_of(dst[(tile * parts + part) * 64 * (n // parts)]), (64, n // parts), "uint8", storage_scope="shared.dyn"
            )
            T.annotate_layout({w: make_hvx_panel_layout(w, paired=True), y: make_hmx_activation_layout(y)})
            acc = T.alloc_shared((64, n // parts), "int32")
            q = T.alloc_shared((64, n // parts), "uint8")
            T.copy(y, q)
            T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
            for i, j in T.Parallel(64, n // parts):
                c = part * (n // parts) + j
                v = acc[i, j] * coeff[0, c] + coeff[1, c] + T.Cast("int32", q[i, j]) * coeff[2, c]
                q[i, j] = T.Cast("uint8", T.clamp(v >> coeff[3, c], 0, 255))
            T.copy(q, y)
