"""Lateral convolution, top-down addition and smoothing in native tiles."""

import numpy as np

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout

from .image_hmx import project, shortcut
from .image_window import neighbors
from .image import LEVELS, image_graph
from .image_residual import layer_data


def lateral_size(level):
    if level == 6:
        return 2048
    h, w = LEVELS[level - 2]
    return h * ((w + 3) // 4 * 4) * 256


def pyramid_parameters(weights, quant, level):
    pair = [l for l in image_graph() if l.name in (f"l{level}", f"p{level}")]
    lateral = layer_data(pair[0], weights, quant)
    if level == 5:
        lateral += bytes([1]) + bytes(3071)
    smooth = layer_data(pair[1], weights, quant)
    return np.frombuffer(lateral, np.uint8), np.frombuffer(smooth, np.uint8)


@T.macro
def upsample(dst, src, tile, height, width):
    """Repeat each coarser site twice horizontally and vertically."""
    x = T.make_tensor_from_addr(
        T.address_of(src[0]), (height // 2 * ((width + 7) // 8) // 16, 8, 16, 32), "uint32", storage_scope="shared.dyn"
    )
    y = T.make_tensor_from_addr(T.address_of(dst[tile * 64 * 256]), (8, 16, 32), "uint32", storage_scope="shared.dyn")
    if width % 8 == 0:
        # Every coarse word feeds two adjacent fine groups.
        for group in T.serial(8):
            pair = tile * 8 + group
            row = pair // (width // 8)
            start = row // 2 * (width // 8) + pair % (width // 8)
            for panel in T.serial(8):
                for j in T.Parallel(32):
                    word = x[start // 16, panel, start % 16, j]
                    y[panel, group * 2, j] = ((word & 255) | ((word & 65280) << 8)) * 257
                    y[panel, group * 2 + 1, j] = (((word >> 16) & 255) | ((word >> 8) & 16711680)) * 257
    else:
        for group in T.serial(16):
            row = (tile * 16 + group) // (width // 4)
            col = (tile * 16 + group) % (width // 4)
            start = (row // 2) * ((width + 7) // 8) + col // 2
            for panel in T.serial(8):
                for j in T.Parallel(32):
                    pair = x[start // 16, panel, start % 16, j] >> ((col % 2) * 16)
                    y[panel, group, j] = ((pair & 255) | ((pair & 65280) << 8)) * 257


def pyramid(level):
    h, w = LEVELS[level - 2]
    c = 256 << (level - 2)
    pitch = (w + 3) // 4 * 4
    sites = h * pitch
    tiles = sites // 64
    workers = 4
    n_x = sites * c
    n_y = sites * 256
    n_hi = lateral_size(level + 1)
    n_lateral = 256 * (c + 16) + 3072
    n_smooth = 256 * (9 * 256 + 16)
    upper = int(level < 5)
    bands = 4 if level == 2 else 1
    part = n_x // bands
    coarse = n_hi // bands
    rounds = (tiles + workers - 1) // workers // bands

    @T.prim_func
    def fpn(
        X: T.Tensor((n_x,), "uint8"),
        Hi: T.Tensor((n_hi,), "uint8"),
        Lateral: T.Tensor((n_lateral,), "uint8"),
        Smooth: T.Tensor((n_smooth,), "uint8"),
        L: T.Tensor((n_y,), "uint8"),
        Y: T.Tensor((h * w, 256), "uint8"),
        zero: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(X, Hi, Lateral, Smooth, L, Y)
            x = T.alloc_global((n_x,), "uint8", scope="global.vtcm")
            smooth = T.alloc_global((n_smooth,), "uint8", scope="global.vtcm")
            hi = T.alloc_global((n_hi,), "uint8", scope="global.vtcm")
            lateral = T.alloc_global((n_lateral,), "uint8", scope="global.vtcm")
            y = T.alloc_global((n_y,), "uint8", scope="global.vtcm")
            tail = T.alloc_global((sites if not upper else 1, 256), "uint8", scope="global.vtcm")
            window = T.alloc_shared((64 * 2304,), "uint8", align=2048)
            tiles_out = T.alloc_shared((64 * 256,), "uint8", align=2048)
            packed = T.make_tensor_from_addr(T.address_of(tiles_out[0]), (64, 256), "uint8", storage_scope="shared.dyn")
            T.annotate_layout({packed: make_hmx_activation_layout(packed)})
            output = T.alloc_shared((64, 256), "uint8")
            if worker == 0:
                T.dma_copy(X[:part], x[:part])
                T.dma_wait(0)
            if worker == 1:
                T.dma_copy(Hi[:coarse], hi[:coarse])
                T.dma_wait(0)
            if worker == 2:
                T.dma_copy(Lateral, lateral)
                T.dma_wait(0)
            T.sync_grid()
            # Fetch both resolutions of the next band during the lateral convolution.
            if worker == 3:
                T.dma_copy(Smooth, smooth)
            for band in T.serial(bands):
                if worker == 0 and band + 1 < bands:
                    T.dma_copy(X[(band + 1) * part : (band + 2) * part], x[(band + 1) * part : (band + 2) * part])
                if worker == 1 and band + 1 < bands:
                    T.dma_copy(Hi[(band + 1) * coarse : (band + 2) * coarse], hi[(band + 1) * coarse : (band + 2) * coarse])
                for i in T.serial(rounds):
                    t = (band * rounds + i) * workers + worker
                    if t < tiles:
                        if upper:
                            upsample(y, hi, t, h, w)
                            shortcut(y, t, x, t * 64 * c, lateral, 0, 256, c, 1)
                        else:
                            project(y, t, x, t * 64 * c, lateral, 0, 256, c)
                T.dma_wait(0)
                T.sync_grid()
            # No finer level consumes the lateral result at P2.
            if level > 2:  # noqa: SIM102 - specialize before generating the worker branch
                if worker == 1:
                    # Smoothing only reads y. Drain this transfer at the
                    # first output wait below, before reusing the DMA queue.
                    T.dma_copy(y, L)
            for i in T.serial(T.ceildiv(tiles, workers)):
                t = i * workers + worker
                if t < tiles:
                    neighbors(window, y, 0, t, 1, h, w, 256, zero)
                    project(tiles_out, 0, window, 0, smooth, 0, 256, 2304)
                    # Only unpack once the preceding DMA has read the output tile.
                    T.dma_wait(0)
                    T.copy(packed, output)
                    if upper:
                        T.dma_copy(output, Y[t * 64 : t * 64 + 64, :])
                    else:
                        T.copy(output, tail[t * 64 : t * 64 + 64, :])
            T.dma_wait(0)
            if not upper:
                T.sync_grid()
                for i in T.serial(2):
                    row = worker * 2 + i
                    T.dma_copy(tail[row * pitch : row * pitch + w, :], Y[row * w : row * w + w, :])
                    T.dma_wait(0)

    return fpn
