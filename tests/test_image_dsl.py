"""Isolate the first C2 reduction and the sliding window in the RGB stem."""

import os

import numpy as np
import pytest
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.session import Session, lower_kernels

from sparsedrive.image_hmx import direct_coefficients, project
from sparsedrive.image_residual import native, residual
from sparsedrive.image_stem8 import pool_row, stem8


@T.prim_func
def first_conv(
    X: T.Tensor((176 * 4096,), "uint8"),
    W: T.Tensor((5120,), "uint8"),
    Y: T.Tensor((176 * 4096,), "uint8"),
):
    with T.Kernel(4, num_workers=4) as worker:
        T.annotate_dma_only(X, W, Y)
        x = T.alloc_global((176 * 4096,), "uint8", scope="global.vtcm")
        w = T.alloc_global((5120,), "uint8", scope="global.vtcm")
        y = T.alloc_global((176 * 4096,), "uint8", scope="global.vtcm")
        if worker == 0:
            T.dma_copy(X, x)
            T.dma_wait(0)
        if worker == 1:
            T.dma_copy(W, w)
            T.dma_wait(0)
        T.sync_grid()
        for i in T.serial(44):
            t = i * 4 + worker
            project(y, t, x, t * 4096, w, 0, 64, 64)
        T.sync_grid()
        if worker == 0:
            T.dma_copy(y, Y)
            T.dma_wait(0)


@T.prim_func
def max_pool(X: T.Tensor((4, 3 * 384 * 64), "uint8"), Y: T.Tensor((4, 16, 176, 64), "uint8")):
    with T.Kernel(4, num_workers=4) as worker:
        T.annotate_dma_only(X, Y)
        ring = T.alloc_shared((3 * 384 * 64,), "uint8", align=2048)
        stripe = T.alloc_shared((16, 176, 64), "uint8", align=2048)
        T.dma_copy(X[worker, :], ring)
        T.dma_wait(0)
        for row in T.serial(16):
            pool_row(stripe, ring, row)
        T.dma_copy(stripe, Y[worker, :, :, :])
        T.dma_wait(0)


def test_image_dsl_lowering():
    conv, pool, c2, stem = lower_kernels([(first_conv, [2]), (max_pool, [1]), (residual(2), [3]), (stem8(), [2])])
    for kernel in (conv, pool):
        assert "TL_HEXAGON_IMPORTED_SOURCE" not in kernel[1]
    for kernel in (conv, c2):
        assert "tl_hexagon_hmx_gemm_int_requant<true, true>(64, 64, 64," in kernel[1]
    for kernel in (pool, stem):
        assert "sd_stem8_pool" not in kernel[1]
        assert "sd_pool_column" not in kernel[1]


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a Hexagon device")
def test_image_dsl_device():
    rng = np.random.default_rng(34)
    x = rng.integers(256, size=(1, 64, 176, 64), dtype=np.uint8)
    w = rng.integers(-127, 128, size=(64, 64), dtype=np.int8)
    scale = np.geomspace(2.0**-18, 0.99999, 64)
    bias = np.linspace(350, -20, 64)
    coeff = direct_coefficients(scale, bias)
    panels = w.reshape(2, 32, 2, 8, 4).transpose(2, 0, 3, 1, 4)
    word, offset, _, _ = np.frombuffer(coeff, "<i4").reshape(2, 4, 32).transpose(1, 0, 2).reshape(4, 64)
    acc = x.astype(np.int64) @ w.T + offset
    q = (((acc << 4) >> (24 - (word >> 10))) * (1024 + (word & 1023))) >> 14
    expected = native(q.clip(0, 255).astype(np.uint8))

    # Test the left edge, ignore padded columns and cross native tile boundaries.
    rings = rng.integers(256, size=(4, 3, 384, 64), dtype=np.uint8)
    rings[:, :, 352:] = 255
    vertical = rings[:, :, :352].max(axis=1)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(vertical, ((0, 0), (1, 0), (0, 0))), 3, axis=1)
    pooled = native(np.repeat(windows[:, None, ::2].max(axis=-1), 16, axis=1))

    with Session([(first_conv, [2]), (max_pool, [1])]) as session:

        def check(kernel, inputs, reference):
            args = [session.buffer(len(data)) for data in inputs]
            for buf, data in zip(args, inputs):
                buf.write(data)
            out = session.buffer(reference.nbytes)
            session.pipeline([(kernel, 0, (*args, out))], 1)
            np.testing.assert_array_equal(np.frombuffer(out.read(), np.uint8), reference.ravel())

        check(session.kernels[0], [native(x).tobytes(), panels.tobytes() + coeff], expected)
        check(session.kernels[1], [native(rings).tobytes()], pooled)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a Hexagon device")
@pytest.mark.parametrize("level", [2, 5])
def test_shortcut_int32_device(level):
    """Force the wide shortcut fallback and distinguish its coefficient slices."""
    from sparsedrive.image_residual import geometry, unpack

    h, w, n, _, _, block_size = geometry(level)
    channels = 4 * n
    rng = np.random.default_rng(200 + level)
    expected = rng.integers(256, size=channels, dtype=np.int32)
    # Zero convolution and shortcut multipliers leave only a per-channel
    # bias. A zero marker after the four vectors selects the fallback.
    coeff = np.stack([np.zeros_like(expected), expected * 256 + 128, np.zeros_like(expected), np.full_like(expected, 8)])
    start = block_size - channels * 20 - 2048
    with Session([(residual(level), [3])]) as session:
        kernel = session.kernels[0]
        x, weights, blocks, out = [session.buffer(plan.nbytes) for plan in kernel.plans[:4]]
        x.write(bytes(x.nbytes))
        weights.write(bytes(weights.nbytes))
        data = np.zeros(blocks.nbytes, dtype=np.uint8)
        data[start : start + coeff.nbytes] = coeff.view(np.uint8).ravel()
        blocks.write(data)
        session.pipeline([(kernel, 0, (x, weights, blocks, out, 1))], 1)
        got = unpack(np.frombuffer(out.read(), np.uint8), h, w, channels)
        np.testing.assert_array_equal(got, np.broadcast_to(expected, got.shape))
