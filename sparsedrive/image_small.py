"""The two coarsest pyramid levels for three views on one cDSP."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout

from .image_hmx import project, shortcut
from .image_pyramid import upsample
from .image_window import neighbors


@T.macro
def compact(tail, dst, worker, view):
    # P5 follows P4 in the arena. Treat the 704 P4 sites as 32 rows
    # of width 22, then drop the two padding columns in each P5 row.
    rows = T.view(tail, (24, 24 * 256))
    out = T.view(dst, (40, 22 * 256))
    i = view * 8 + worker * 2
    j = 32 + worker * 2
    T.dma_copy(rows[i : i + 2, : 22 * 256], out[j : j + 2, :])


@T.prim_func
def small_pyramid(
    X5: T.Tensor((3 * 192 * 2048,), "uint8"),
    W5: T.Tensor((531456,), "uint8"),
    S5: T.Tensor((593920,), "uint8"),
    X4: T.Tensor((3 * 704 * 1024,), "uint8"),
    W4: T.Tensor((269312,), "uint8"),
    S4: T.Tensor((593920,), "uint8"),
    L: T.Tensor((3 * 704 * 256,), "uint8"),
    Y0: T.Tensor((880, 256), "uint8"),
    Y1: T.Tensor((880, 256), "uint8"),
    Y2: T.Tensor((880, 256), "uint8"),
    zero5: T.int32,
    zero4: T.int32,
):
    with T.Kernel(4, num_workers=4) as worker:
        T.annotate_dma_only(X5, W5, S5, X4, W4, S4, L, Y0, Y1, Y2)
        x5 = T.alloc_global((3 * 192 * 2048,), "uint8", scope="global.vtcm")
        x4 = T.alloc_global((3 * 704 * 1024,), "uint8", scope="global.vtcm")
        w5 = T.alloc_global((531456,), "uint8", scope="global.vtcm")
        w4 = T.alloc_global((269312,), "uint8", scope="global.vtcm")
        s5 = T.alloc_global((593920,), "uint8", scope="global.vtcm")
        s4 = T.alloc_global((593920,), "uint8", scope="global.vtcm")
        y5 = T.alloc_global((3 * 192 * 256,), "uint8", scope="global.vtcm")
        y4 = T.alloc_global((3 * 704 * 256,), "uint8", scope="global.vtcm")
        tail = T.alloc_global((3 * 192, 256), "uint8", scope="global.vtcm")
        window = T.alloc_shared((64 * 2304,), "uint8", align=2048)
        tile = T.alloc_shared((64 * 256,), "uint8", align=2048)
        packed = T.make_tensor_from_addr(T.address_of(tile[0]), (64, 256), "uint8", storage_scope="shared.dyn")
        T.annotate_layout({packed: make_hmx_activation_layout(packed)})
        output = T.alloc_shared((64, 256), "uint8")
        if worker == 0:
            T.dma_copy(X5, x5)
            T.dma_wait(0)
        if worker == 1:
            T.dma_copy(W5, w5)
            T.dma_wait(0)
        if worker == 2:
            T.dma_copy(S5, s5)
        T.sync_grid()
        for i in T.serial(3):
            t = i * 4 + worker
            if t < 9:
                project(y5, t, x5, t * 64 * 2048, w5, 0, 256, 2048)
        T.dma_wait(0)
        T.sync_grid()
        # Bring C4 and its lateral filters in while smoothing P5. Keep
        # the unsmoothed lateral in VTCM for the next top-down addition.
        if worker == 0:
            T.dma_copy(X4, x4)
        if worker == 1:
            T.dma_copy(W4, w4)
        for i in T.serial(3):
            t = i * 4 + worker
            if t < 9:
                neighbors(window, y5, t // 3 * 192 * 256, t % 3, 1, 8, 22, 256, zero5)
                project(tile, 0, window, 0, s5, 0, 256, 2304)
                T.copy(packed, tail[t * 64 : t * 64 + 64, :])
        T.dma_wait(0)
        T.sync_grid()
        compact(tail, Y0, worker, 0)
        compact(tail, Y1, worker, 1)
        compact(tail, Y2, worker, 2)
        if worker == 2:
            T.dma_copy(S4, s4)
        for i in T.serial(9):
            t = i * 4 + worker
            if t < 33:
                view = t // 11
                a = T.make_tensor_from_addr(T.address_of(y5[view * 192 * 256]), (192 * 256,), "uint8", storage_scope="shared.dyn")
                b = T.make_tensor_from_addr(T.address_of(y4[view * 704 * 256]), (704 * 256,), "uint8", storage_scope="shared.dyn")
                upsample(b, a, t % 11, 16, 44)
                shortcut(y4, t, x4, t * 64 * 1024, w4, 0, 256, 1024, 1)
        T.dma_wait(0)
        T.sync_grid()
        if worker == 3:
            T.dma_copy(y4, L)
        for i in T.serial(9):
            t = i * 4 + worker
            if t < 33:
                view = t // 11
                row = t % 11 * 64
                neighbors(window, y4, view * 704 * 256, t % 11, 1, 16, 44, 256, zero4)
                project(tile, 0, window, 0, s4, 0, 256, 2304)
                T.dma_wait(0)
                T.copy(packed, output)
                if view == 0:
                    T.dma_copy(output, Y0[row : row + 64, :])
                elif view == 1:
                    T.dma_copy(output, Y1[row : row + 64, :])
                else:
                    T.dma_copy(output, Y2[row : row + 64, :])
        T.dma_wait(0)
