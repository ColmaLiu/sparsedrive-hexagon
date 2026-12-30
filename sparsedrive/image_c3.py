"""Three C3 views. Only the first input needs to arrive in bands."""

import numpy as np

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout
from .image import read_layer
from .image_hmx import direct_coefficients, project, requantize, shortcut
from .image_window import downsample, neighbors


def expansion(layer, weights, quant):
    """Two identity panels give the shortcut coefficient 254 in the accumulator."""
    w, b = read_layer(weights, layer)
    sx, zx = quant[layer.source]
    sy, zy = quant[layer.name]
    ss, zs = quant[layer.add]
    skip = ss / sy
    scale = skip / 254
    code = np.rint(w.astype(np.float64).reshape(512, 128) * sx / sy / scale).clip(-127, 127).astype(np.int8)
    bias = b.astype(np.float64) / sy + zy - skip * zs - code.sum(1) * zx * scale
    coeff = direct_coefficients(np.full(512, scale), bias)
    eye = np.eye(64, dtype=np.int8) * 127
    chunks = []
    for panel, block in enumerate(code.reshape(8, 64, 128)):
        matrix = np.concatenate((block, eye, eye), axis=1)
        chunks.append(matrix.reshape(2, 32, 8, 8, 4).transpose(2, 0, 3, 1, 4).tobytes())
        chunks.append(coeff[panel * 1024 : (panel + 1) * 1024])
    return b"".join(chunks)


def batched_c3(shape, *, accum=False):
    h, w, n, c, pc, size = shape
    nx = 4 * h * w * c
    ny = h * w * 4 * n
    wb = n * (4 * n + 16)
    wc = wb + n * (9 * n + 16)
    w0 = 4 * n * (c + 16)
    if accum:
        size = wc + 512 * (256 + 16)
    quarter = nx // 4
    tile = 64 * 4 * n

    @T.prim_func
    def stage(
        X: T.Tensor((3 * nx,), "uint8"),
        Proj: T.Tensor((pc,), "uint8"),
        Blocks: T.Tensor((4, size), "uint8"),
        Y: T.Tensor((3 * ny,), "uint8"),
        steps: T.int32,
    ):
        with T.Kernel(4, num_workers=4) as worker:
            T.annotate_dma_only(X, Proj, Blocks, Y)
            raw = T.alloc_global((nx,), "uint8", scope="global.vtcm")
            a = T.alloc_global((ny,), "uint8", scope="global.vtcm")
            y = T.alloc_global((ny,), "uint8", scope="global.vtcm")
            weights = T.alloc_global((pc + 4 * size,), "uint8", scope="global.vtcm")
            window = T.alloc_shared((64 * 9 * n,), "uint8", align=2048)
            if accum:
                b = T.alloc_global((4 * 16384,), "uint8", scope="global.vtcm")
            else:
                b = T.alloc_shared((64 * n,), "uint8", align=2048)
            if worker == 0:
                T.dma_copy(X[:quarter], raw[:quarter])
                T.dma_wait(0)
            if worker == 1:
                T.dma_copy(Proj, weights[:pc])
                T.dma_wait(0)
            # Each block reads the same filters for all views. The first
            # reduction is packed beside the skip in Proj.
            if worker == 2:
                T.dma_copy(Blocks[0, wb:], weights[pc + wb : pc + size])
                for j in T.serial(3):
                    T.dma_copy(Blocks[j + 1, :], weights[pc + (j + 1) * size : pc + (j + 2) * size])
            for view in T.serial(3):
                T.sync_grid()
                # Pipeline the four bands of the first view only.
                for band in T.serial(4):
                    if worker == 0 and band < 3 and view == 0:
                        start = (band + 1) * quarter
                        T.dma_copy(X[start : start + quarter], raw[start : start + quarter])
                    for i in T.serial(11):
                        t = band * 44 + i * 4 + worker
                        project(a, t, raw, t * (64 * c), weights, w0, 128, 256)
                    if band < 3 and view == 0:
                        if worker == 0:
                            T.dma_wait(0)
                        T.sync_grid()
                for i in T.serial(11):
                    t = i * 4 + worker
                    downsample(window, raw, 0, t, 32, 88, 256)
                    project(y, t, window, 0, weights, 0, 512, 256)
                T.dma_wait(0)
                for block in T.serial(4):
                    if block == 0 or block < steps:
                        base = pc + block * size
                        if block > 0:
                            for i in T.serial(11):
                                t = i * 4 + worker
                                project(a, t, y, t * tile, weights, base, 128, 512)
                        T.sync_grid()
                        if view < 2 and block == 0:
                            pos = (view + 1) * nx
                            # The input has no readers after the projection.
                            # Each worker fetches one quarter of the next view.
                            r = worker * quarter
                            T.dma_copy(X[pos + r : pos + r + quarter], raw[r : r + quarter])
                        for i in T.serial(11):
                            t = i * 4 + worker
                            if block == 0:
                                neighbors(window, a, 0, t, 2, 32, 88, 128, 0)
                            else:
                                neighbors(window, a, 0, t, 1, 32, 88, 128, 0)
                            project(b, worker * 2 if accum else 0, window, 0, weights, base + wb, 128, 1152)
                            if accum:
                                for panel in T.serial(8):
                                    pos = (t * 8 + panel) * 4096
                                    T.copy(y[pos : pos + 4096], b[worker * 16384 + 8192 : worker * 16384 + 12288])
                                    expand(y, pos, b, worker, weights, base + wc + panel * (64 * 272))
                            else:
                                shortcut(y, t, b, 0, weights, base + wc, 512, 128, 4)
                            if block + 1 >= steps or block == 3:
                                off = view * ny + t * tile
                                T.dma_wait(0)
                                T.dma_copy(y[t * tile : (t + 1) * tile], Y[off : off + tile])
                        T.dma_wait(0)
                        if block < 3:
                            T.sync_grid()

    return stage


@T.macro
def expand(dest, pos, b, worker, weights, offset):
    # Read the 128 expansion inputs once and the same 64 shortcut channels twice.
    source = T.make_tensor_from_addr(T.address_of(b[worker * 16384]), (192, 64), "uint8", storage_scope="shared.dyn")
    w = T.make_tensor_from_addr(T.address_of(weights[offset]), (64, 256), "int8", storage_scope="shared.dyn")
    coeff = T.make_tensor_from_addr(T.address_of(weights[offset + 64 * 256]), (2, 4, 32), "int32", storage_scope="shared.dyn")
    y = T.make_tensor_from_addr(T.address_of(dest[pos]), (64, 64), "uint8", storage_scope="shared.dyn")
    x = T.alloc_shared((64, 256), "uint8", align=2048)
    q = T.alloc_shared((64, 64), "uint8")
    acc = T.alloc_shared((64, 64), "int32")
    T.annotate_layout(
        {source: make_hmx_activation_layout(source), w: make_hvx_panel_layout(w, paired=True), y: make_hmx_activation_layout(y)}
    )
    for i, j in T.Parallel(64, 256):
        x[i, j] = source[i + (j // 64 - j // 192) * 64, j % 64]
    T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
    requantize(q, acc, coeff, 64)
    T.copy(q, y)
