"""INT8 7x7 RGB convolution with a three-row native max-pooling window."""

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout
from .image import RGB_MEAN, RGB_STD
from .image_hmx import direct_data, project

PIXEL_PADDING = int.from_bytes(np.rint(RGB_MEAN).astype(np.uint8).tobytes(), "little")


def pack_rgb8(images):
    if images.shape != (1, 6, 3, 256, 704) or images.dtype != np.float32:
        raise ValueError("Expected six normalized views in float32 NCHW order")
    x = images[0] * RGB_STD[:, None, None] + RGB_MEAN[:, None, None]
    np.rint(x, out=x)
    return np.ascontiguousarray(x.clip(0, 255).astype(np.uint8).transpose(0, 2, 3, 1))


def stem_parameters(weight, bias, quant):
    # Put each 21-byte strip in its own 32-channel panel. The final
    # eleven inputs may belong to the next patch and carry zero weight.
    strips = weight.transpose(0, 2, 3, 1).reshape(64, 7, 21)
    padded = np.pad(strips, ((0, 0), (0, 0), (0, 11))).transpose(0, 2, 1)[:, :, :, None]
    return np.frombuffer(direct_data(padded, bias, quant["pixel_rgb"], quant["pool"]), np.uint8)


@T.macro
def pool_row(stripe, ring, row):
    """3x3 max, stride two. Each native group interleaves four sites."""
    # A pair spans eight sites in one 32-channel panel. Use the first
    # 352 sites of the 384-site row, carrying the last word across tiles.
    rows = T.view(ring, (3, 6, 2, 16, 128))
    out = T.view(stripe, (44, 2, 16, 32), dtype="uint32")
    for panel in T.serial(2):
        prev = T.alloc_shared((32,), "uint32")
        for j in T.Parallel(32):
            prev[j] = T.uint32(0)
        for pair in T.serial(44):
            v = T.alloc_shared((2, 128), "uint8")
            for h in T.unroll(2):
                for j in T.Parallel(128):
                    v[h, j] = T.max(
                        rows[0, pair // 8, panel, pair % 8 * 2 + h, j],
                        T.max(rows[1, pair // 8, panel, pair % 8 * 2 + h, j], rows[2, pair // 8, panel, pair % 8 * 2 + h, j]),
                    )
            x = T.view(v, (2, 32), dtype="uint32")
            # In each halfword the low byte is a center and the high one
            # its right neighbor. Shift a pair to align the left neighbors.
            left = T.alloc_shared((2, 32), "uint32")
            for j in T.Parallel(32):
                left[0, j] = (prev[j] >> 16) | (x[0, j] << 16)
                left[1, j] = (x[0, j] >> 16) | (x[1, j] << 16)
                prev[j] = x[1, j]
            # Only the high byte of each halfword survives. Unsigned max
            # compares these first and so also resolves ties correctly.
            hh = T.view(v, (128,), dtype="uint16")
            lh = T.view(left, (128,), dtype="uint16")
            r = T.alloc_shared((128,), "uint16")
            for j in T.Parallel(128):
                r[j] = T.max(hh[j] << 8, T.max(hh[j], lh[j]))
            # Keep bytes 1 and 3 of each word and pack four maxima per channel.
            z = T.view(r, (2, 32), dtype="uint32")
            dst = row * 44 + pair
            for j in T.Parallel(32):
                out[dst // 16, panel, dst % 16, j] = (
                    ((z[0, j] >> 8) & 255) | ((z[0, j] >> 16) & 65280) | ((z[1, j] << 8) & 16711680) | ((z[1, j] >> 24) << 24)
                )


@T.macro
def pack_rows(rows, rgb, worker):
    """Read a 64-row stripe with a five-row upper and two-row lower halo."""
    # Three vectors put the repeated RGB triple back on a vector boundary.
    fill = T.alloc_shared((384,), "uint8")
    for j in T.serial(384):
        fill[j] = T.Cast("uint8", PIXEL_PADDING >> ((j % 3) * 8))
    for i in T.serial(71):
        if worker * 64 + i < 5 or worker * 64 + i >= 261:
            for j in T.serial(6):
                T.copy(fill, rows[i, j * 384 : j * 384 + 384])
        else:
            T.copy(fill[:128], rows[i, :128])
            T.copy(fill[128:], rows[i, 2048:2304])
        T.copy(fill[:128], rows[i, 2304:])
    if worker == 0:
        T.dma_copy(rgb[0:66, :], rows[5:71, 9:2121])
    elif worker == 3:
        T.dma_copy(rgb[187:256, :], rows[:69, 9:2121])
    else:
        T.dma_copy(rgb[worker * 64 - 5 : worker * 64 + 66, :], rows[:, 9:2121])
    T.dma_wait(0)


@T.macro
def pack_panel(packed, rows, tile, row):
    windows = T.make_tensor_from_addr(T.address_of(rows[row, tile * 384]), (64, 32), "uint8", strides=(6, 1), storage_scope="shared.dyn")
    start = (tile * 71 + row) * 64
    T.copy(windows, packed[start : start + 64, :])


def stem8():
    size = 64 * (224 + 16)

    @T.prim_func
    def rgb8(
        X: T.Tensor((256, 704 * 3), "uint8"),
        Weights: T.Tensor((size,), "uint8"),
        Y: T.Tensor((64, 176, 64), "uint8"),
    ):
        with T.Kernel(4, num_workers=4) as worker:
            T.annotate_dma_only(X, Weights, Y)
            params = T.alloc_shared((size,), "uint8", align=128)
            ring = T.alloc_shared((3 * 384 * 64,), "uint8", align=2048)
            stripe = T.alloc_shared((16, 176, 64), "uint8", align=2048)
            rows = T.alloc_shared((71, 2432), "uint8")
            panels = T.alloc_shared((6 * 71 * 2048,), "uint8", align=2048)
            T.dma_copy(Weights, params)
            pack_rows(rows, X, worker)
            packed = T.make_tensor_from_addr(T.address_of(panels[0]), (6 * 71 * 64, 32), "uint8", storage_scope="shared.dyn")
            T.annotate_layout({packed: make_hmx_activation_layout(packed)})
            # The next product reuses five rows and needs only two fresh panels.
            for tile in T.serial(6):
                for i in T.serial(5):
                    pack_panel(packed, rows, tile, i)
            if worker == 0:
                T.clear(ring[: 384 * 64])
            for turn in T.serial(33):
                row = worker * 32 + turn - 1
                for tile in T.serial(6):
                    for i in T.serial(2):
                        pack_panel(packed, rows, tile, 5 + 2 * turn + i)
                    if row >= 0:
                        start = (tile * 71 + 2 * turn) * 2048
                        project(ring, turn % 3 * 6 + tile, panels, start, params, 0, 64, 224)
                if turn > 0 and turn % 2 == 0:
                    pool_row(stripe, ring, turn // 2 - 1)
            T.dma_copy(stripe, Y[worker * 16 : worker * 16 + 16, :, :])
            T.dma_wait(0)

    return rgb8
