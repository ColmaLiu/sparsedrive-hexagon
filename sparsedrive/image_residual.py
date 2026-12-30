"""Resident INT8 bottlenecks with four-pixel HMX tiles across layers."""

import numpy as np
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.env import current_environment

from .image_window import downsample, neighbors
from .image_hmx import direct_data, project, shortcut
from .image import image_graph, LEVELS, read_layer

DEPTH = (3, 4, 6, 3)


def geometry(level):
    if level not in range(2, 6):
        raise ValueError("Expected C2 to C5")
    h, w = LEVELS[level - 2]
    n = 64 << (level - 2)
    inputs = n if level == 2 else 2 * n
    projection = (inputs + 16) * 5 * n
    block = n * (17 * n + 16 * 6)
    return h, w, n, inputs, projection, block + 16 * n + 2048


def native(features):
    """[camera, height, width, channels] to native HMX byte tiles."""
    b, h, w, c = features.shape
    if w % 4:
        features = np.pad(features, ((0, 0), (0, 0), (0, -w % 4), (0, 0)))
        w = features.shape[2]
    return np.ascontiguousarray(features.reshape(b, h * w // 64, 16, 4, c // 32, 32).transpose(0, 1, 4, 2, 5, 3))


def unpack(tiles, height, width, channels):
    pitch = (width + 3) // 4 * 4
    t = tiles.reshape(-1, height * pitch // 64, channels // 32, 16, 32, 4)
    return t.transpose(0, 1, 3, 5, 2, 4).reshape(-1, height, pitch, channels)[:, :, :width]


def fixed_point(codes, scale, bias, skip):
    """Per-channel multiply and shift with a worst-case signed int32 bound."""
    bound = np.abs(codes.astype(np.int32)).sum(1) * 255
    shifts = np.full(len(scale), 29, dtype=np.int64)
    while np.all(shifts >= 1):
        unit = 1 << shifts
        mult = np.rint(scale * unit).astype(np.int64)
        add = np.rint(bias * unit).astype(np.int64) + unit // 2
        other = np.rint(skip * unit).astype(np.int64)
        worst = bound * mult + abs(add) + 255 * other
        bad = (mult > 65535) | (worst > np.iinfo(np.int32).max)
        if not bad.any():
            if ((mult == 0) & (scale * bound > 0.5)).any():
                raise ValueError("Unrepresentable output scale")
            return np.stack([mult, add, other, shifts]).astype("<i4")
        shifts[bad] -= 1
    raise ValueError("No safe requantization shift")


def layer_data(l, weights, quant):
    sx, zx = quant[l.source]
    w, b = read_layer(weights, l)
    if not l.add or 0 < round(8192 * quant[l.add][0] / quant[l.name][0]) < 32768:
        return direct_data(w, b, quant[l.source], quant[l.name], quant.get(l.add))
    # The skip scale does not fit a halfword. Fall back to an INT32 sum.
    sy, zy = quant[l.name]
    if zx or (l.relu and zy):
        raise ValueError("Expected unsigned post-ReLU inputs")
    ss, zs = quant[l.add]
    skip = ss / sy
    sw = abs(w).max((1, 2, 3)) / 127
    sw[sw == 0] = 1
    flat = w.transpose(0, 2, 3, 1).reshape(l.outputs, -1)
    codes = np.rint(flat / sw[:, None]).astype(np.int8)
    panels = codes.reshape(l.outputs // 64, 2, 32, -1, 8, 4).transpose(0, 3, 1, 4, 2, 5)
    params = fixed_point(codes, sw * np.float32(sx / sy), b / np.float32(sy) + np.float32(zy) - skip * zs, skip)
    return panels.tobytes() + params.tobytes() + bytes(l.outputs * 4 + 2048)


def parameters(weights, quant, level, *, c3_accum=False):
    """Filter panels followed by their per-channel fixed point coefficients."""
    _, _, n, _, projection, block = geometry(level)
    layers = [l for l in image_graph() if l.name.startswith(f"c{level}")]
    if level == 3 and c3_accum:
        from .image_c3 import expansion

        data = [(expansion if l.add else layer_data)(l, weights, quant) for l in layers]
        block = sum(map(len, data[-3:]))
    else:
        data = [layer_data(l, weights, quant) for l in layers]
    # Block zero uses a separate projection with fewer input columns.
    blocks = bytes(n * (4 * n + 16)) + b"".join(data[2:])
    return np.frombuffer(b"".join(data[:2]), np.uint8).reshape(projection), np.frombuffer(blocks, np.uint8).reshape(DEPTH[level - 2], block)


@T.macro
def project_c4(X, Proj, Blocks, a, y, weights, window, worker, page, wb, block_size, inputs, w0):
    # One input fits beside the projection and the useful part of block zero.
    # Reduce the first 20 tiles while the rest arrive, then project the skip.
    stride = 64 * 512
    size = 44 * stride
    prefix = 20 * stride
    if worker == 1:
        T.dma_copy(Proj, weights[:inputs])
        T.dma_wait(0)
    if worker == 2:
        T.dma_copy(Blocks[0, wb:], weights[page + wb : page + block_size])
    for view in T.serial(3):
        if worker == 0:
            T.dma_copy(X[view * size : view * size + prefix], weights[inputs : inputs + prefix])
            T.dma_wait(0)
            T.dma_copy(X[view * size + prefix : (view + 1) * size], weights[inputs + prefix : inputs + size])
        T.sync_grid()
        for i in T.serial(11):
            if i == 5:
                if worker == 0:
                    T.dma_wait(0)
                T.sync_grid()
            t = i * 4 + worker
            project(a, view * 44 + t, weights, inputs + t * stride, weights, w0, 256, 512)
        for i in T.serial(3):
            t = i * 4 + worker
            if t < 11:
                downsample(window, weights, inputs, t, 16, 44, 512)
                project(y, view * 11 + t, window, 0, weights, 0, 1024, 512)
        if view == 2 and worker == 2:
            T.dma_wait(0)
        T.sync_grid()


def residual(level, *, c3_accum=False):
    board = current_environment().get("HEXAGON_DSP_ARCH") == "v73"
    if level == 2 and board:
        from .image_shifted import shifted_stage

        return shifted_stage(geometry(level))

    if level == 3 and board:
        from .image_c3 import batched_c3

        return batched_c3(geometry(level), accum=c3_accum)

    batch = level == 4 and board
    four = level == 5 and board
    cameras = 3 if level == 5 or batch else 1
    h, w, n, c, projection, block_size = geometry(level)
    depth = DEPTH[level - 2]
    workers = 2 if level == 5 and not four else 4
    if level == 2 and current_environment().get("HEXAGON_DSP_ARCH") == "v79":
        workers = 6
    down = int(level > 2)
    src_tiles = h * w * (4 if down else 1) // 64
    tiles = h * ((w + 3) // 4 * 4) // 64
    # The input dies with the projection. Overlay that space with the
    # block filters, with a second filter bank for the smaller stages.
    src_per_view, tiles_per_view = src_tiles, tiles
    src_tiles *= cameras
    tiles *= cameras
    prefetch = level < 5
    # Deep activations must start on a 2048-byte tile boundary.
    inputs = (projection + 2047) // 2048 * 2048
    page = max(inputs + src_tiles * 64 * c, block_size)
    storage = (page + (block_size if prefetch else 0) + 2047) // 2048 * 2048
    out = n * 4
    parts = 4 if cameras > 1 else 1
    tile_bytes = 64 * out
    k = n * 9
    # C3 reads 2.75 MiB. Reduce each quarter while DMA brings
    # the next one in, then downsample once the last copy is ready.
    bands = 4 if level == 3 else 1
    band_tiles = src_tiles // bands
    chunk = band_tiles * 64 * c
    loader = 2 if bands > 1 else 0
    w0 = out * (c + 16)
    wb = n * (out + 16)
    wc = wb + n * (k + 16)

    # In C4 block zero has no reduction filter. Use its empty prefix
    # for the end of the input. After projection the gap between the
    # two filter banks holds four independent 3x3 windows.
    if batch:
        page = inputs + src_per_view * 64 * c - wb
        storage = page + block_size
        assert block_size + workers * 64 * k <= page
    if four:
        # Slice the wide INT32 fallback into 64 channels per worker.
        # Keep three windows beyond C5's single filter bank. The fourth
        # fits in the dead part of a after the first block's final grid.
        parts = 32
        storage = block_size + 3 * 64 * k
        assert storage >= inputs + src_tiles * 64 * c
        assert tiles * 64 * n + 64 * k <= src_tiles * 64 * n

    @T.prim_func
    def stage(
        X: T.Tensor((src_tiles * 64 * c,), "uint8"),
        Proj: T.Tensor((projection,), "uint8"),
        Blocks: T.Tensor((depth, block_size), "uint8"),
        Y: T.Tensor((tiles * 64 * out,), "uint8"),
        steps: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(X, Proj, Blocks, Y)
            a = T.alloc_global((src_tiles * 64 * n,), "uint8", scope="global.vtcm")
            y = T.alloc_global((tiles * 64 * out,), "uint8", scope="global.vtcm")
            weights = T.alloc_global((storage,), "uint8", scope="global.vtcm")
            window = T.alloc_shared((64 * (c if batch or four else k),), "uint8", align=2048)
            b = T.alloc_shared((64 * n,), "uint8", align=2048)
            if batch:
                project_c4(X, Proj, Blocks, a, y, weights, window, worker, page, wb, block_size, inputs, w0)
            else:
                if worker == 0:
                    T.dma_copy(X[:chunk], weights[inputs : inputs + chunk])
                    T.dma_wait(0)
                if worker == 1:
                    T.dma_copy(Proj, weights[:projection])
                    T.dma_wait(0)
                T.sync_grid()
                if prefetch:  # noqa: SIM102 - specialize the DMA schedule before testing worker IDs
                    if worker == loader:
                        T.dma_copy(Blocks[0, wb:], weights[page + wb : page + block_size])
                for band in T.serial(bands):
                    if bands > 1:  # noqa: SIM102 - static specialization
                        if worker == 0 and band + 1 < bands:
                            start = (band + 1) * chunk
                            T.dma_copy(X[start : start + chunk], weights[inputs + start : inputs + start + chunk])
                    for i in T.serial(T.ceildiv(band_tiles, workers)):
                        t = i * workers + worker
                        if t < band_tiles:
                            tile = band * band_tiles + t
                            project(a, tile, weights, inputs + tile * 64 * c, weights, w0, n, c)
                    if bands > 1:  # noqa: SIM102 - static specialization
                        if band + 1 < bands:
                            if worker == 0:
                                T.dma_wait(0)
                            T.sync_grid()
                for i in T.serial(T.ceildiv(tiles, workers)):
                    t = i * workers + worker
                    if t < tiles:
                        if down:
                            downsample(window, weights, inputs + (t // tiles_per_view) * src_per_view * 64 * c, t % tiles_per_view, h, w, c)
                            project(y, t, window, 0, weights, 0, out, c)
                        else:
                            project(y, t, weights, inputs + t * 64 * c, weights, 0, out, c)
                if prefetch:  # noqa: SIM102 - static specialization
                    if worker == loader:
                        T.dma_wait(0)
                T.sync_grid()
            for block in T.serial(depth):
                if block == 0 or block < steps:
                    base = ((block + 1) % 2) * page if prefetch else 0
                    if prefetch:
                        if worker == 0 and block + 1 < steps and block + 1 < depth:
                            T.dma_copy(Blocks[block + 1, :], weights[block % 2 * page : block % 2 * page + block_size])
                    else:
                        # Split the large filters. Later 1x1 reductions
                        # arrive while the preceding shortcut is running.
                        if worker == 0:
                            T.dma_copy(Blocks[block, wb:wc], weights[wb:wc])
                        elif not four or worker == 1:
                            T.dma_copy(Blocks[block, wc:], weights[wc:block_size])
                    if block > 0:
                        for i in T.serial(T.ceildiv(tiles, workers)):
                            t = i * workers + worker
                            if t < tiles:
                                project(a, t, y, t * 64 * out, weights, base, n, out)
                    if not prefetch:
                        T.dma_wait(0)
                    T.sync_grid()
                    if not prefetch:  # noqa: SIM102 - static specialization
                        if worker == 0 and block + 1 < steps and block + 1 < depth:
                            T.dma_copy(Blocks[block + 1, :wb], weights[:wb])
                    for i in T.serial(T.ceildiv(tiles, workers)):
                        if four:
                            # Three rows of three tiles in block zero. Worker
                            # three skips those rows and joins the next block.
                            index = T.if_then_else(block == 0, T.if_then_else(worker == 3, tiles, i * 3 + worker), i * 4 + worker)
                        else:
                            index = i * workers + worker
                        if index < tiles:
                            # Make the bound explicit for the DMA verifier,
                            # which does not follow the conditional index.
                            t = index % tiles if four else index
                            if four and worker == 3:
                                patch4 = T.make_tensor_from_addr(
                                    T.address_of(a[tiles * 64 * n]), (64 * k,), "uint8", storage_scope="shared.dyn"
                                )
                                neighbors(patch4, a, (t // tiles_per_view) * tiles_per_view * 64 * n, t % tiles_per_view, 1, h, w, n, 0)
                                project(b, 0, patch4, 0, weights, base + wb, n, k)
                            else:
                                if batch or four:
                                    patch = T.make_tensor_from_addr(
                                        T.address_of(weights[block_size + (worker % (3 if four else 4)) * 64 * k]),
                                        (64 * k,),
                                        "uint8",
                                        storage_scope="shared.dyn",
                                    )
                                else:
                                    patch = window
                                if block == 0 and down == 1:
                                    neighbors(patch, a, (t // tiles_per_view) * src_per_view * 64 * n, t % tiles_per_view, 2, h, w, n, 0)
                                else:
                                    neighbors(patch, a, (t // tiles_per_view) * tiles_per_view * 64 * n, t % tiles_per_view, 1, h, w, n, 0)
                                project(b, 0, patch, 0, weights, base + wb, n, k)
                            shortcut(y, t, b, 0, weights, base + wc, out, n, parts)
                            # Only the last block writes DDR. The next tile
                            # can execute while DMA drains the previous one.
                            if block + 1 >= steps or block + 1 == depth:
                                T.dma_wait(0)
                                T.dma_copy(y[t * tile_bytes : (t + 1) * tile_bytes], Y[t * tile_bytes : (t + 1) * tile_bytes])
                    T.dma_wait(0)
                    T.sync_grid()

    return stage
