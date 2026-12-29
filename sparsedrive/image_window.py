"""Convolution windows in four-site HMX layout, one word per channel."""

from tilelang.hexagon import language as T


@T.macro
def downsample(dst, src, offset, tile, height, width, channels):
    """Select alternate rows and columns for the first shortcut of a stage."""
    x = T.make_tensor_from_addr(
        T.address_of(src[offset]), (height * width // 16, channels // 32, 16, 32), "uint32", storage_scope="shared.dyn"
    )
    y = T.make_tensor_from_addr(T.address_of(dst[0]), (channels // 32, 16, 32), "uint32", storage_scope="shared.dyn")
    for group in T.serial(16):
        pixel = tile * 16 + group
        col = pixel % ((width + 3) // 4)
        start = pixel // ((width + 3) // 4) * width + col * 2
        # C5 has only two sites in the final group.
        end = start + T.Cast("int32", col * 4 + 2 < width)
        for panel in T.serial(channels // 32):
            for j in T.Parallel(32):
                a = x[start // 16, panel, start % 16, j]
                b = x[end // 16, panel, end % 16, j]
                y[panel, group, j] = (a & 255) | ((a >> 8) & 65280) | ((b & 255) << 16) | ((b & 16711680) << 8)


@T.macro
def neighbors(dst, src, offset, tile, stride, height, width, channels, zero):
    """Gather all nine positions for 64 convolutions. Shift words to move one site."""
    x = T.make_tensor_from_addr(
        T.address_of(src[offset]),
        (height * stride * ((width * stride + 3) // 4) // 16, channels // 32, 16, 32),
        "uint32",
        storage_scope="shared.dyn",
    )
    y = T.make_tensor_from_addr(T.address_of(dst[0]), (3, 3, channels // 32, 16, 32), "uint32", storage_scope="shared.dyn")
    pad = T.Cast("uint32", zero) * 16843009
    # Interior tiles have all three source rows and a group on either
    # side. Walk each row contiguously and fix only the image boundaries.
    pitch = width // 4
    if stride == 1 and width % 4 == 0 and pitch > 8 and tile * 16 > pitch and tile * 16 + 16 + pitch < height * pitch:
        first = (pitch - (tile * 16) % pitch) % pitch
        for r in T.serial(3, annotations={"hexagon.unroll_count": 3}):
            for panel in T.serial(channels // 32):
                for group in T.serial(16, annotations={"hexagon.unroll_count": 16}):
                    center = tile * 16 + (r - 1) * pitch + group
                    for j in T.Parallel(32):
                        a = x[center // 16, panel, center % 16, j]
                        p = x[(center - 1) // 16, panel, (center - 1) % 16, j]
                        b = x[(center + 1) // 16, panel, (center + 1) % 16, j]
                        y[r, 0, panel, group, j] = (p >> 24) | (a << 8)
                        y[r, 1, panel, group, j] = a
                        y[r, 2, panel, group, j] = (a >> 8) | (b << 24)
                if first < 16:
                    for j in T.Parallel(32):
                        y[r, 0, panel, first, j] = (pad >> 24) | (y[r, 1, panel, first, j] << 8)
                if first > 0 and first <= 16:
                    for j in T.Parallel(32):
                        y[r, 2, panel, first - 1, j] = (y[r, 1, panel, first - 1, j] >> 8) | (pad << 24)
                # With more than eight groups per row there can be at most two edges of each kind.
                if pitch <= 16:
                    if first + pitch < 16:
                        for j in T.Parallel(32):
                            y[r, 0, panel, first + pitch, j] = (pad >> 24) | (y[r, 1, panel, first + pitch, j] << 8)
                    if first + pitch <= 16:
                        for j in T.Parallel(32):
                            y[r, 2, panel, first + pitch - 1, j] = (y[r, 1, panel, first + pitch - 1, j] >> 8) | (pad << 24)
    else:
        for group in T.serial(16):
            pixel = tile * 16 + group
            col = pixel % ((width + 3) // 4)
            for r in T.serial(3):
                row = pixel // ((width + 3) // 4) * stride + r - 1
                if row < 0 or row >= height * stride:
                    for panel in T.serial(3 * channels // 32):
                        for j in T.Parallel(32):
                            y[r, panel // (channels // 32), panel % (channels // 32), group, j] = pad
                else:
                    center = row * ((width * stride + 3) // 4) + col * stride
                    more = col * 4 + 4 // stride < width
                    before = center - T.Cast("int32", col > 0)
                    after = center + T.Cast("int32", more)
                    for panel in T.serial(channels // 32):
                        for j in T.Parallel(32):
                            a = x[center // 16, panel, center % 16, j]
                            b = T.if_then_else(more, x[after // 16, panel, after % 16, j], pad)
                            p = T.if_then_else(col > 0, x[before // 16, panel, before % 16, j], pad)
                            if stride == 2:
                                # Take the odd and even bytes of two adjacent groups.
                                y[r, 0, panel, group, j] = (p >> 24) | (a & 65280) | ((a >> 8) & 16711680) | ((b & 65280) << 16)
                                y[r, 1, panel, group, j] = (a & 255) | ((a >> 8) & 65280) | ((b & 255) << 16) | ((b & 16711680) << 8)
                                y[r, 2, panel, group, j] = ((a >> 8) & 255) | ((a >> 16) & 65280) | ((b & 65280) << 8) | ((b >> 24) << 24)
                            else:
                                right = (a >> 8) | (b << 24)
                                y[r, 0, panel, group, j] = (p >> 24) | (a << 8)
                                y[r, 1, panel, group, j] = a
                                y[r, 2, panel, group, j] = T.if_then_else(col * 4 + 4 > width, (right & 255) | ((pad >> 8) << 8), right)
