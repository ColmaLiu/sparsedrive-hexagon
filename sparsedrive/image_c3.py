"""Three C3 views. Only the first input needs to arrive in bands."""

from tilelang.hexagon import language as T
from .image_hmx import project, shortcut
from .image_window import downsample, neighbors


def batched_c3(shape):
    h, w, n, c, pc, size = shape
    nx = 4 * h * w * c
    ny = h * w * 4 * n
    wb = n * (4 * n + 16)
    wc = wb + n * (9 * n + 16)
    w0 = 4 * n * (c + 16)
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
                            project(b, 0, window, 0, weights, base + wb, 128, 1152)
                            shortcut(y, t, b, 0, weights, base + wc, 512, 128, 4)
                            if block + 1 >= steps or block == 3:
                                off = view * ny + t * tile
                                T.dma_wait(0)
                                T.dma_copy(y[t * tile : (t + 1) * tile], Y[off : off + tile])
                        T.dma_wait(0)
                        if block < 3:
                            T.sync_grid()

    return stage
