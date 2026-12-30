"""P3 and P2 on three views with resident filters and overlapped input DMA."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout

from .image import LEVELS
from .image_hmx import project, shortcut
from .image_pyramid import lateral_size, smooth_strips, upsample
from .image_window import neighbors


def fine_pyramid(level):
    if level not in (2, 3):
        raise ValueError("Expected P2 or P3")
    h, w = LEVELS[level - 2]
    c = 256 << (level - 2)
    n_x = h * w * c
    n_y = h * w * 256
    n_hi = lateral_size(level + 1)
    n_lateral = 256 * (c + 16) + 3072
    n_smooth = 256 * (9 * 256 + 16)
    coarse = n_hi // 4
    part = n_x // 4
    copies = 3 if level == 3 else 1

    @T.prim_func
    def fpn(
        X: T.Tensor((3 * n_x,), "uint8"),
        Hi: T.Tensor((3 * n_hi,), "uint8"),
        Lateral: T.Tensor((n_lateral,), "uint8"),
        Smooth: T.Tensor((n_smooth,), "uint8"),
        L: T.Tensor((copies * n_y,), "uint8"),
        Y0: T.Tensor((h * w, 256), "uint8"),
        Y1: T.Tensor((h * w, 256), "uint8"),
        Y2: T.Tensor((h * w, 256), "uint8"),
        zero: T.int32,
    ):
        with T.Kernel(4, num_workers=4) as worker:
            T.annotate_dma_only(X, Hi, Lateral, Smooth, L, Y0, Y1, Y2)
            x = T.alloc_global(((2 if level == 3 else 1) * n_x,), "uint8", scope="global.vtcm")
            smooth = T.alloc_global((n_smooth,), "uint8", scope="global.vtcm")
            hi = T.alloc_global((copies * n_hi,), "uint8", scope="global.vtcm")
            lateral = T.alloc_global((n_lateral,), "uint8", scope="global.vtcm")
            y = T.alloc_global((copies * n_y,), "uint8", scope="global.vtcm")
            tiles_out = T.alloc_shared((16384,), "uint8", align=2048)
            packed = T.make_tensor_from_addr(T.address_of(tiles_out[0]), (64, 256), "uint8", storage_scope="shared.dyn")
            T.annotate_layout({packed: make_hmx_activation_layout(packed)})
            if worker == 0:
                if level == 3:
                    T.dma_copy(X[:n_x], x[:n_x])
                else:
                    T.dma_copy(X[:part], x[3 * part : 4 * part])
                T.dma_wait(0)
            if worker == 1:
                if level == 3:
                    T.dma_copy(Hi, hi)
                else:
                    T.dma_copy(Hi[:coarse], hi[:coarse])
                T.dma_wait(0)
            if worker == 2:
                T.dma_copy(Lateral, lateral)
                T.dma_wait(0)
            T.sync_grid()
            if worker == 3:
                T.dma_copy(Smooth, smooth)
            if level == 3:
                # Two alternating C3 input slots. Retain all three lateral
                # maps until they have been sent to P2 and smoothed for P3.
                window = T.alloc_shared((64 * 2304,), "uint8", align=2048)
                output = T.alloc_shared((64, 256), "uint8")
                for view in T.serial(3):
                    if worker == 0 and view < 2:
                        dst = (view + 1) % 2 * n_x
                        T.dma_copy(X[(view + 1) * n_x : (view + 2) * n_x], x[dst : dst + n_x])
                    for i in T.serial(11):
                        m = i * 4 + worker
                        t = view * 44 + m
                        upsample(y, hi, t, 96, 88)
                        shortcut(y, t, x, view % 2 * n_x + m * 64 * 512, lateral, 0, 256, 512, 1)
                    T.dma_wait(0)
                    T.sync_grid()
                if worker == 1:
                    T.dma_copy(y, L)
                for i in T.serial(33):
                    t = i * 4 + worker
                    row = t % 44 * 64
                    neighbors(window, y, t // 44 * n_y, t % 44, 1, 32, 88, 256, zero)
                    project(tiles_out, 0, window, 0, smooth, 0, 256, 2304)
                    T.dma_wait(0)
                    T.copy(packed, output)
                    if t < 44:
                        T.dma_copy(output, Y0[row : row + 64, :])
                    elif t < 88:
                        T.dma_copy(output, Y1[row : row + 64, :])
                    else:
                        T.dma_copy(output, Y2[row : row + 64, :])
                T.dma_wait(0)
            else:
                # The final quarter of x is outside the four smoothing
                # windows. Start there so the next view can arrive early.
                for view in T.serial(3):
                    for band in T.serial(4):
                        if worker == 0 and band < 3:
                            start = view * n_x + (band + 1) * part
                            T.dma_copy(X[start : start + part], x[band * part : (band + 1) * part])
                        if worker == 1 and band < 3:
                            offset = view * n_hi + (band + 1) * coarse
                            T.dma_copy(Hi[offset : offset + coarse], hi[(band + 1) * coarse : (band + 2) * coarse])
                        for i in T.serial(11):
                            m = i * 4 + worker
                            t = band * 44 + m
                            upsample(y, hi, t, 64, 176)
                            shortcut(y, t, x, (band + 3) % 4 * part + m * 64 * 256, lateral, 0, 256, 256, 1)
                        T.dma_wait(0)
                        T.sync_grid()
                    if worker == 0 and view < 2:
                        T.dma_copy(X[(view + 1) * n_x : (view + 1) * n_x + part], x[3 * part : 4 * part])
                    if worker == 1 and view < 2:
                        T.dma_copy(Hi[(view + 1) * n_hi : (view + 1) * n_hi + coarse], hi[:coarse])
                    smooth_strips(x, y, smooth, tiles_out, packed, Y0, Y1, Y2, view, worker, zero)
                    T.sync_grid()

    return fpn
