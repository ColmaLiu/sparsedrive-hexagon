"""Front camera convolutions with on-chip windows and pooling."""

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout, make_hmx_weight_layout
from .dense import tiles


def ego_weights(weight):
    """Reorder the reduction axis from channel, y, x to y, x, channel."""
    return tiles(np.asarray(weight).reshape(256, 256, 9).transpose(0, 2, 1).reshape(256, 2304))


@T.macro
def _windows(a, image, base, stride: int):
    """Pack one 3x3 tap at a time, including borders and the final tile."""
    panel = T.alloc_shared((64, 256), "float16")
    for tap in T.serial(9):
        for i in T.serial(64):
            p = base + i
            y = p // (22 // stride) * stride + tap // 3 - 1
            x = p % (22 // stride) * stride + tap % 3 - 1
            if p < 176 // (stride * stride) and y >= 0 and y < 8 and x >= 0 and x < 22:
                for j in T.Parallel(256):
                    panel[i, j] = image[y * 22 + x, j]
            else:
                for j in T.Parallel(256):
                    panel[i, j] = T.float16(0)
        T.copy(panel, a[:, tap * 256 : (tap + 1) * 256])


def ego_kernel(workers):
    @T.prim_func
    def ego(
        out: T.Tensor((256,), "float32"),
        x: T.Tensor((176, 256), "float16"),
        w0: T.Tensor((256 * 2304,), "float16"),
        b0: T.Tensor((256,), "float32"),
        w1: T.Tensor((256 * 2304,), "float16"),
        b1: T.Tensor((256,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            T.annotate_dma_only(w0, w1)
            t0 = T.alloc_global((256 * 2304,), "float16", scope="global.vtcm")
            t1 = T.alloc_global((256 * 2304,), "float16", scope="global.vtcm")
            m0 = T.make_tensor_from_addr(T.address_of(t0[0]), (256, 2304), "float16", storage_scope="shared.dyn")
            m1 = T.make_tensor_from_addr(T.address_of(t1[0]), (256, 2304), "float16", storage_scope="shared.dyn")
            pixels = T.alloc_global((176, 256), "float16", scope="global.vtcm")
            a = T.alloc_shared((64, 2304), "float16")
            z = T.alloc_shared((64, 256), "float32")
            T.annotate_layout(
                {
                    a: make_hmx_activation_layout(a),
                    m0: make_hmx_weight_layout(m0, True),
                    m1: make_hmx_weight_layout(m1, True),
                }
            )
            if wk == 0:
                T.dma_copy(w0, t0)
            if wk == 1:
                T.dma_copy(w1, t1)
            if wk < 3:
                _windows(a, x, wk * 64, 1)
            T.dma_wait()
            T.sync_grid()
            if wk < 3:
                T.gemm(a, m0, z, transpose_B=True, clear_accum=True)
                for i in T.serial(T.min(64, 176 - wk * 64)):
                    for j in T.Parallel(256):
                        pixels[wk * 64 + i, j] = T.Cast("float16", z[i, j] + b0[j])
            T.sync_grid()
            if wk == 0:
                _windows(a, pixels, 0, 2)
                T.gemm(a, m1, z, transpose_B=True, clear_accum=True)
                for i in T.serial(64):
                    for j in T.Parallel(256):
                        z[i, j] = T.if_then_else(i < 44, T.max(z[i, j] + b1[j], T.float32(0)), T.float32(0))
                pool = T.alloc_shared((256,), "float32")
                T.reduce_sum(z, pool, dim=0)
                for j in T.Parallel(256):
                    out[j] = pool[j] * T.float32(1 / 44)

    return ego
