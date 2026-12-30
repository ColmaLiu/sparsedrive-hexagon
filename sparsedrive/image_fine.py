"""P3 and P2 on three views with resident filters and overlapped input DMA."""

from tilelang.hexagon import language as T
from tilelang.hexagon.intrinsics.crouton import make_hmx_activation_layout

from .image import LEVELS
from .image_hmx import project, shortcut
from .image_pyramid import lateral_size, smooth_strips, upsample
from .image_window import neighbors


def fine_pyramid(level, *, tap6=False):
    if level not in (2, 3):
        raise ValueError("Expected P2 or P3")
    h, w = LEVELS[level - 2]
    c = 256 << (level - 2)
    n_x = h * w * c
    n_y = h * w * 256
    n_hi = lateral_size(level + 1)
    n_lateral = 256 * (c + 16) + 3072
    if tap6 and level != 2:
        raise ValueError("Six-tap smoothing requires P2")
    n_smooth = 256 * ((6 if tap6 else 9) * 256 + 16)
    coarse = n_hi // 4
    part = n_x // 4
    # Four six-tap windows occupy 36 tiles each. Keep the prefetched
    # quarter of the next image beyond them, including during smoothing.
    first = 4 * 36 * 16384 if tap6 else 3 * part
    capacity = 2 * n_x if level == 3 else first + part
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
            x = T.alloc_global((capacity,), "uint8", scope="global.vtcm")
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
                    T.dma_copy(X[:part], x[first : first + part])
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
                            if tap6:
                                off = T.if_then_else(band == 0, first, (band - 1) * part)
                                shortcut(y, t, x, off + m * 64 * 256, lateral, 0, 256, 256, 1)
                            else:
                                shortcut(y, t, x, (band + 3) % 4 * part + m * 64 * 256, lateral, 0, 256, 256, 1)
                        T.dma_wait(0)
                        T.sync_grid()
                    if worker == 0 and view < 2:
                        T.dma_copy(X[(view + 1) * n_x : (view + 1) * n_x + part], x[first : first + part])
                    if worker == 1 and view < 2:
                        T.dma_copy(Hi[(view + 1) * n_hi : (view + 1) * n_hi + coarse], hi[:coarse])
                    if tap6:
                        six_taps(x, y, smooth, tiles_out, packed, Y0, Y1, Y2, view, worker, zero)
                    else:
                        smooth_strips(x, y, smooth, tiles_out, packed, Y0, Y1, Y2, view, worker, zero)
                    T.sync_grid()

    return fpn


@T.macro
def six_taps(x, y, smooth, tiles_out, packed, Y0, Y1, Y2, view, worker, zero):
    window = T.make_tensor_from_addr(T.address_of(x[worker * 36 * 16384]), (36 * 16384,), "uint8", storage_scope="shared.dyn")
    group = T.alloc_shared((8 * 64, 256), "uint8")
    y0 = T.view(Y0, (64, 176 * 256))
    y1 = T.view(Y1, (64, 176 * 256))
    y2 = T.view(Y2, (64, 176 * 256))
    for pair in T.serial(5):
        six_band(window, y, smooth, tiles_out, packed, group, y0, y1, y2, view, worker % 2 * 32, pair * 2 + worker // 2, zero, 8)
    six_band(window, y, smooth, tiles_out, packed, group, y0, y1, y2, view, worker * 16, 10, zero, 4)
    T.dma_wait(0)


@T.macro
def six_band(window, y, smooth, tiles_out, packed, group, y0, y1, y2, view, top, strip, zero, rows: int):
    # The two sequences read alternating rows as (centre,right) or (left,right).
    # Both use nine rows. The unused left/right pairs at steps 0 and 9
    # alias a row that has not arrived yet or one that has already expired.
    src = T.make_tensor_from_addr(T.address_of(y[0]), (176, 8, 16, 32), "uint32", storage_scope="shared.dyn")
    slots = T.view(window, (18, 2, 8, 16, 32), dtype="uint32")
    pad = T.Cast("uint32", zero) * 16843009
    output = T.view(group, (8, 16384))
    for step in T.serial(rows + 2):
        centre = step + step % 2 * 8
        side = step + (1 - step % 2) * 8
        for q in T.serial(4):
            row = top + q * rows + step - 1
            if row < 0 or row >= 64:
                for vec in T.serial(16):
                    for j in T.Parallel(128):
                        slots[centre, vec // 8, vec % 8, q * 4 + j // 32, j % 32] = pad
            else:
                base = row * 44 + strip * 4
                tile = base // 16
                start = base % 16
                prev = base - T.Cast("int32", base > 0)
                after = base + 3 + T.Cast("int32", base < 2812)
                for panel in T.serial(8):
                    for j in T.Parallel(32):
                        left = T.if_then_else(strip == 0, pad, src[prev // 16, panel, prev % 16, j])
                        a = src[tile, panel, start + 0, j]
                        b = src[tile, panel, start + 1, j]
                        c = src[tile, panel, start + 2, j]
                        d = src[tile, panel, start + 3, j]
                        right = T.if_then_else(strip == 10, pad, src[after // 16, panel, after % 16, j])
                        slots[centre, 0, panel, q * 4 + 0, j] = a
                        slots[centre, 1, panel, q * 4 + 0, j] = (a >> 8) | (b << 24)
                        slots[side, 0, panel, q * 4 + 0, j] = (left >> 24) | (a << 8)
                        slots[side, 1, panel, q * 4 + 0, j] = (a >> 8) | (b << 24)
                        slots[centre, 0, panel, q * 4 + 1, j] = b
                        slots[centre, 1, panel, q * 4 + 1, j] = (b >> 8) | (c << 24)
                        slots[side, 0, panel, q * 4 + 1, j] = (a >> 24) | (b << 8)
                        slots[side, 1, panel, q * 4 + 1, j] = (b >> 8) | (c << 24)
                        slots[centre, 0, panel, q * 4 + 2, j] = c
                        slots[centre, 1, panel, q * 4 + 2, j] = (c >> 8) | (d << 24)
                        slots[side, 0, panel, q * 4 + 2, j] = (b >> 24) | (c << 8)
                        slots[side, 1, panel, q * 4 + 2, j] = (c >> 8) | (d << 24)
                        slots[centre, 0, panel, q * 4 + 3, j] = d
                        slots[centre, 1, panel, q * 4 + 3, j] = (d >> 8) | (right << 24)
                        slots[side, 0, panel, q * 4 + 3, j] = (c >> 24) | (d << 8)
                        slots[side, 1, panel, q * 4 + 3, j] = (d >> 8) | (right << 24)
        if step >= 2:
            phase = step - 2
            project(tiles_out, 0, window, (centre - 2) * 32768, smooth, 0, 256, 1536)
            if step == 2:
                T.dma_wait(0)
            T.copy(packed, group[phase * 64 : phase * 64 + 64, :])
    # Four pitched copies restore the original row order in DDR.
    for q in T.serial(4):
        r = top + q * rows
        if view == 0:
            T.dma_copy(output[:rows, q * 4096 : q * 4096 + 4096], y0[r : r + rows, strip * 4096 : strip * 4096 + 4096])
        elif view == 1:
            T.dma_copy(output[:rows, q * 4096 : q * 4096 + 4096], y1[r : r + rows, strip * 4096 : strip * 4096 + 4096])
        else:
            T.dma_copy(output[:rows, q * 4096 : q * 4096 + 4096], y2[r : r + rows, strip * 4096 : strip * 4096 + 4096])
