"""Padded 64-channel stage. Tiles on each worker cover exactly 16 image rows."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from tilelang.hexagon.intrinsics.panel import make_hvx_panel_layout

from .image_hmx import project, requantize, shortcut


@T.macro
def spatial(b, a, tile, weights, offset):
    # The middle tile is at row 192 of a seven-tile view. The first
    # and last taps start at rows 11 and 373, including the two halos.
    source = T.make_tensor_from_addr(T.address_of(a[tile * 4096]), (448, 64), "uint8", storage_scope="shared.dyn")
    w = T.make_tensor_from_addr(T.address_of(weights[offset]), (64, 576), "int8", storage_scope="shared.dyn")
    coeff = T.make_tensor_from_addr(T.address_of(weights[offset + 64 * 576]), (2, 4, 32), "int32", storage_scope="shared.dyn")
    y = T.make_tensor_from_addr(T.address_of(b[0]), (64, 64), "uint8", storage_scope="shared.dyn")
    x = T.alloc_shared((64, 576), "uint8", align=2048)
    q = T.alloc_shared((64, 64), "uint8")
    acc = T.alloc_shared((64, 64), "int32")
    T.annotate_layout(
        {source: make_hmx_activation_layout(source), w: make_hvx_panel_layout(w, paired=True), y: make_hmx_activation_layout(y)}
    )
    for i, j in T.Parallel(64, 576):
        x[i, j] = source[i + 11 + (j // 192) * 180 + (j // 64) % 3, j % 64]
    T.gemm(x, w, acc, transpose_B=True, clear_accum=True)
    requantize(q, acc, coeff, 64)
    T.copy(q, y)


@T.macro
def pad_tile(local, raw, tile):
    """Insert one zero group of four sites after each 44 real groups."""
    p = T.make_tensor_from_addr(T.address_of(raw[0]), (176, 2, 16, 32), "uint32", storage_scope="shared.dyn")
    q = T.make_tensor_from_addr(T.address_of(local[0]), (2, 16, 32), "uint32", storage_scope="shared.dyn")
    for group in T.serial(16):
        at = tile * 16 + group
        u = at - at // 45
        if at % 45 == 44:
            for j, k in T.Parallel(2, 32):
                q[j, group, k] = T.uint32(0)
        else:
            for j, k in T.Parallel(2, 32):
                q[j, group, k] = p[u // 16, j, u % 16, k]


@T.macro
def zero_end(a, tile):
    # Even a zero input can produce a nonzero bias. Restore the gutter
    # after every reduction so that a shifted load sees true padding.
    q = T.make_tensor_from_addr(T.address_of(a[(tile + 3) * 4096]), (2, 16, 32), "uint32", storage_scope="shared.dyn")
    last = 44 - (tile * 16) % 45
    if last < 16:
        for j, k in T.Parallel(2, 32):
            q[j, last, k] = T.uint32(0)


@T.macro
def compact(local, y, tile):
    """Gather 16 consecutive groups of four real sites, skipping padding."""
    p = T.make_tensor_from_addr(T.address_of(y[0]), (180, 8, 16, 32), "uint32", storage_scope="shared.dyn")
    q = T.make_tensor_from_addr(T.address_of(local[0]), (8, 16, 32), "uint32", storage_scope="shared.dyn")
    for group in T.serial(16):
        at = tile * 16 + group
        u = at + at // 44
        for j in T.serial(8, annotations={"hexagon.unroll_count": 8}):
            for k in T.Parallel(32):
                q[j, group, k] = p[u // 16, j, u % 16, k]


def shifted_stage(shape):
    """Run all three C2 blocks at pitch 180, then restore compact tiles."""
    _, _, n, _, projection, block_size = shape
    w0 = 256 * (64 + 16)
    wb = n * (256 + 16)
    wc = wb + n * (576 + 16)

    @T.prim_func
    def stage(
        X: T.Tensor((720896,), "uint8"),
        Proj: T.Tensor((projection,), "uint8"),
        Blocks: T.Tensor((3, block_size), "uint8"),
        Y: T.Tensor((2883584,), "uint8"),
        steps: T.int32,
    ):
        with T.Kernel(4, num_workers=4) as worker:
            T.annotate_dma_only(X, Proj, Blocks, Y)
            # The reduced map needs three extra guard tiles at each end.
            a = T.alloc_global((186 * 4096,), "uint8", scope="global.vtcm")
            y = T.alloc_global((180 * 16384,), "uint8", scope="global.vtcm")
            weights = T.alloc_global((projection + 3 * block_size,), "uint8", scope="global.vtcm")
            raw = T.alloc_global((720896,), "uint8", scope="global.vtcm")
            b = T.alloc_shared((4096,), "uint8", align=2048)
            packed = T.alloc_shared((16384,), "uint8", align=2048)
            if worker == 0:
                T.dma_copy(X, raw)
            if worker == 1:
                T.dma_copy(Proj, weights[:projection])
            for i in T.Parallel(3072):
                a[worker * 3072 + i] = T.uint8(0)
                a[183 * 4096 + worker * 3072 + i] = T.uint8(0)
            T.dma_wait(0)
            T.sync_grid()
            if worker == 0:
                for step in T.serial(3):
                    T.dma_copy(Blocks[step, :], weights[projection + step * block_size : projection + (step + 1) * block_size])
            for i in T.serial(45):
                t = worker * 45 + i
                pad_tile(b, raw, t)
                project(a, t + 3, b, 0, weights, w0, 64, 64)
                project(y, t, b, 0, weights, 0, 256, 64)
                zero_end(a, t)
            T.dma_wait(0)
            for block in T.serial(3):
                if block == 0 or block < steps:
                    base = projection + block * block_size
                    if block > 0:
                        for i in T.serial(45):
                            t = worker * 45 + i
                            project(a, t + 3, y, t * 16384, weights, base, 64, 256)
                            zero_end(a, t)
                    T.sync_grid()
                    for i in T.serial(45):
                        t = worker * 45 + i
                        spatial(b, a, t, weights, base + wb)
                        shortcut(y, t, b, 0, weights, base + wc, 256, 64, 1)
                        # Each worker owns 16 rows. After the first padded
                        # tile, every tile completes one compact tile.
                        if (block + 1 >= steps or block == 2) and i > 0:
                            d = worker * 44 + T.max(i - 1, 0)
                            T.dma_wait(0)
                            compact(packed, y, d)
                            T.dma_copy(packed, Y[d * 16384 : (d + 1) * 16384])
                    T.dma_wait(0)
                    T.sync_grid()

    return stage
