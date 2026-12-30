"""Spatially binned SparseDrive sampling on Hexagon."""

from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.env import current_environment

from .common import detection_stripe, q10_attention
from .geometry import _sampling_projection


@T.macro
def _camera_column(table, scores, bias, i, p: int, start: int, col, q10: bool):
    for j in T.Parallel(32):
        table[i, j] = scores[start, col + j]
        table[p + i, j] = T.float32(0)
    for c in T.serial(1, 6):
        for j in T.Parallel(32):
            table[i, j] = T.max(table[i, j], scores[start + c, col + j])
    if q10:
        # Convert the six 32-lane rows together, three full HVX registers.
        z = T.alloc_shared((6, 32), "float16")
        zf = T.alloc_shared((6, 32), "float32")
        for c in T.serial(6):
            for j in T.Parallel(32):
                zf[c, j] = (scores[start + c, col + j] - table[i, j]) * T.float32(1.4426950408889634)
        T.copy(zf, z)
        for c, j in T.Parallel(6, 32):
            z[c, j] = T.exp2(z[c, j])
        T.copy(z, zf)
    for c in T.serial(6):
        for j in T.Parallel(32):
            if q10:
                x = zf[c, j]
            else:
                x = T.exp(scores[start + c, col + j] - table[i, j])
            table[(2 + c) * p + i, j] = x
            table[p + i, j] += x
    for j in T.Parallel(32):
        table[i, j] -= bias[i * 32 + j]


@T.macro
def _camera_table(table, logits, bias, rows: int, p: int, worker, workers: int, raw: bool, q10: bool = False):
    """Factor the softmax across all six cameras before visibility tests."""
    if raw:
        scores = T.alloc_shared((6, 64), "float32")
        for t in T.serial(T.ceildiv(p, workers * 2)):
            base = (t * workers + worker) * 2
            if base < p:
                for c in T.serial(6):
                    for k in T.Parallel(64):
                        scores[c, k] = T.Cast("float32", logits[c, base * 32 + k])
                for half in T.unroll(2, explicit=True):
                    i = base + half
                    if i < p:
                        for c in T.serial(6):
                            for j in T.Parallel(32):
                                scores[c, half * 32 + j] += bias[i * 32 + j]
                        _camera_column(table, scores, bias, i, p, 0, half * 32, q10)
    else:
        for t in T.serial(T.ceildiv(p, workers)):
            i = t * workers + worker
            if i < p:
                _camera_column(table, logits, bias, i, p, rows, i * 32, q10)


@T.macro
def _factors(packed, table, q, logits, rows: int, p: int, worker, workers: int, bias, raw: bool, q10: bool = False):
    # The source is [level, point, group]. A chunk holds four sets of eight groups.
    peak = T.alloc_shared((32,), "float32")
    mass = T.alloc_shared((32,), "float32")
    inv = T.alloc_shared((8,), "float32")
    # Round the pitch up to a whole half register. Every padding lane
    # belongs to its own row, including for an odd point count.
    pitch = (p + 1) // 2 * 64
    if p % 2 == 1:
        for j in T.Parallel(32):
            q[p, j] = T.float32(0)
    for t in T.serial((6 + workers - 1) // workers):
        c = t * workers + worker
        if c < 6:
            for j in T.Parallel(p // 2 * 64):
                packed[c, j] = T.Cast("float16", table[(2 + c) * p + j // 32, j % 32])
            if p % 2 == 1:
                for j in T.Parallel(32):
                    packed[c, (p - 1) * 32 + j] = T.Cast("float16", table[(3 + c) * p - 1, j])
    for t in T.serial((rows + workers - 1) // workers):
        r = worker + t * workers
        if r < rows:
            T.fill(peak, T.float32(-3.0e38))
            T.clear(mass)
            if raw:
                # Widen full registers. A single group has only 32 halves.
                for j in T.Parallel(pitch):
                    q[j // 32, j % 32] = T.Cast("float32", logits[6 + r, j])
            for i in T.serial(p):
                for j in T.Parallel(32):
                    if raw:
                        x = (q[i, j] + bias[i * 32 + j]) + table[i, j]
                    else:
                        x = logits[r, i * 32 + j] + table[i, j]
                    q[i, j] = x
                    peak[j] = T.max(peak[j], x)
            for j in T.serial(8):
                inv[j] = T.max(T.max(peak[j], peak[j + 8]), T.max(peak[j + 16], peak[j + 24]))
            for j in T.Parallel(32):
                peak[j] = inv[j % 8]
            if q10:
                # Subtract in float and convert a full padded row at a time.
                z = T.alloc_shared(((p + 1) // 2 * 2, 32), "float16")
                for i in T.serial(p):
                    for j in T.Parallel(32):
                        q[i, j] = (q[i, j] - peak[j]) * T.float32(1.4426950408889634)
                for j in T.Parallel(pitch):
                    z[j // 32, j % 32] = T.Cast("float16", q[j // 32, j % 32])
                for i, j in T.Parallel((p + 1) // 2 * 2, 32):
                    z[i, j] = T.exp2(z[i, j])
                for j in T.Parallel(pitch):
                    q[j // 32, j % 32] = T.Cast("float32", z[j // 32, j % 32])
            for i in T.serial(p):
                for j in T.Parallel(32):
                    if q10:
                        x = q[i, j]
                    else:
                        x = T.exp(q[i, j] - peak[j])
                        q[i, j] = x
                    mass[j] += table[p + i, j] * x
            # Scale the query factor away from half subnormals. Undo it in _combine.
            for j in T.serial(8):
                inv[j] = T.float32(16384) / ((mass[j] + mass[j + 8]) + (mass[j + 16] + mass[j + 24]))
            for j in T.Parallel(pitch):
                packed[6 + r, j] = T.Cast("float16", q[j // 32, j % 32] * inv[j % 8])


@T.macro
def _visible(points, xyz, proj, rows: int, p: int, n: int, split: bool, worker, workers: int, planar: bool, use_mask: bool):
    """Project full vectors, then compact each camera range in point order."""
    coords = T.view(points, dtype="float32")
    src = T.view(xyz, (3, n) if planar else (rows * p, 3))
    lanes = T.alloc_shared((3, 32), "float32")
    uv = T.alloc_shared((2, 32), "float32")
    keep = T.alloc_shared((1, 32), "uint32" if use_mask else "float32")
    count = T.alloc_shared((1,), "uint32" if use_mask else "float32")
    if use_mask:
        pending = T.alloc_local((1,), "uint32")
    valid = T.alloc_local((1,), "int32")
    tasks = 12 if split else 6
    # Each half owns whole HVX vectors. An odd final vector belongs to
    # the second half, which may have one fewer vector of real points.
    groups = n // 64 if split else n // 32
    for task in T.serial((tasks + workers - 1) // workers):
        task_id = task * workers + worker
        if task_id < tasks:
            cam = task_id % 6
            half = task_id // 6
            start = half * groups * 32
            valid[0] = 0
            active = groups - half if split and (rows * p + 31) // 32 % 2 else groups
            for i in T.serial(active):
                # Read a full final vector without crossing the end of xyz.
                base = T.min(start + i * 32, rows * p - 32)
                if planar:
                    for j in T.Parallel(32):
                        lanes[0, j] = src[0, base + j]
                        lanes[1, j] = src[1, base + j]
                        lanes[2, j] = src[2, base + j]
                else:
                    for j in T.serial(32):
                        lanes[0, j] = src[base + j, 0]
                        lanes[1, j] = src[base + j, 1]
                        lanes[2, j] = src[base + j, 2]
                zero = T.uint32(0) if use_mask else T.float32(0)
                full = T.uint32(4294967295) if use_mask else T.float32(32)
                # Box points often straddle the image boundary. A positive
                # denominator makes an entire group with dx <= 0 invisible.
                if use_mask and p == 13:
                    for j in T.Parallel(32):
                        x = lanes[0, j]
                        y = lanes[1, j]
                        z = lanes[2, j]
                        dx = proj[cam, 0, 0] * x + proj[cam, 0, 1] * y + proj[cam, 0, 2] * z + proj[cam, 0, 3]
                        uv[0, j] = dx
                        keep[0, j] = T.if_then_else(dx > T.float32(0), T.uint32(1), T.uint32(0))
                    T.reduce_bitor(keep, count, dim=1)
                if not use_mask or p != 13 or count[0] != zero:
                    for j in T.Parallel(32):
                        x = lanes[0, j]
                        y = lanes[1, j]
                        z = lanes[2, j]
                        if use_mask and p == 13:
                            dx = uv[0, j]
                        else:
                            dx = proj[cam, 0, 0] * x + proj[cam, 0, 1] * y + proj[cam, 0, 2] * z + proj[cam, 0, 3]
                        dy = proj[cam, 1, 0] * x + proj[cam, 1, 1] * y + proj[cam, 1, 2] * z + proj[cam, 1, 3]
                        depth = proj[cam, 2, 0] * x + proj[cam, 2, 1] * y + proj[cam, 2, 2] * z + proj[cam, 2, 3]
                        denom = T.max(depth, T.float32(1e-5))
                        uv[0, j] = dx / (denom * T.float32(704))
                        uv[1, j] = dy / (denom * T.float32(256))
                    # Screen 32 points together before stable compaction.
                    for j in T.Parallel(32):
                        u = uv[0, j]
                        v = uv[1, j]
                        visible = (u > 0) & (u < 1) & (v > 0) & (v < 1)
                        if use_mask:
                            keep[0, j] = T.if_then_else(visible, T.uint32(1) << T.Cast("uint32", j), T.uint32(0))
                        else:
                            keep[0, j] = T.if_then_else(visible, T.float32(1), T.float32(0))
                    if use_mask:
                        T.reduce_bitor(keep, count, dim=1)
                    else:
                        T.reduce_sum(keep, count, dim=1)
                if count[0] > zero:
                    if count[0] == full and base == start + i * 32:
                        first = 32 + half * (n // 2) + valid[0]
                        for j in T.Parallel(32):
                            index = base + j
                            # Exact floor(index / p) for index < 30000
                            # with p = 300 or index < 11700 with p = 13.
                            if p == 300:
                                row_id = (index * 55925) >> 24
                            else:
                                row_id = (index * 20165) >> 18
                            coords[cam, first + j] = uv[0, j]
                            coords[cam, first + j + n] = uv[1, j]
                            points[cam, first + j + 2 * n] = (row_id << 16) | (index - row_id * p)
                        valid[0] += 32
                    elif use_mask:
                        # Drop lanes already emitted before the overlapping tail.
                        # Visit the remaining bits from low to high to keep point order.
                        # The exponent of a nonzero unsigned power of two
                        # gives its bit index exactly, including bit 31.
                        skip = start + i * 32 - base
                        pending[0] = count[0] & (full << T.Cast("uint32", skip))
                        while pending[0] != T.uint32(0):
                            word = pending[0]
                            single = word & (T.uint32(0) - word)
                            exponent = T.reinterpret(T.Cast("float32", single), "int32") >> 23
                            j = T.min(31, T.max(0, exponent - 127))
                            at = 32 + half * (n // 2) + valid[0]
                            coords[cam, at] = uv[0, j]
                            coords[cam, at + n] = uv[1, j]
                            points[cam, at + 2 * n] = (((base + j) // p) << 16) | ((base + j) % p)
                            valid[0] += 1
                            pending[0] = word & (word - T.uint32(1))
                    else:
                        for j in T.serial(start + i * 32 - base, 32):
                            u = uv[0, j]
                            v = uv[1, j]
                            if keep[0, j] != T.float32(0):
                                at = 32 + half * (n // 2) + valid[0]
                                coords[cam, at] = u
                                coords[cam, at + n] = v
                                points[cam, at + 2 * n] = (((base + j) // p) << 16) | ((base + j) % p)
                                valid[0] += 1
            # The bin arithmetic reads a full last vector. Padding is
            # excluded when linking records, including on a split camera.
            for i in T.serial(valid[0], T.ceildiv(valid[0], 32) * 32):
                coords[cam, 32 + half * (n // 2) + i] = T.float32(0)
                coords[cam, 32 + half * (n // 2) + i + n] = T.float32(0)
                points[cam, 32 + half * (n // 2) + i + 2 * n] = 0
            points[cam, half] = valid[0]


@T.macro
def _assign(jobs, points, worker, workers: int):
    """Static rotation for four workers, stable least-loaded placement for six."""
    if workers == 4:
        for c in T.serial(6):
            jobs[960 + 2 * c] = c
            jobs[961 + 2 * c] = (c + worker) % 4
        jobs[1023] = 6
    else:
        count = T.alloc_local((6,), "int32")
        load = T.alloc_local((6,), "int32")
        camera = T.alloc_local((1,), "int32")
        best = T.alloc_local((1,), "int32")
        size = T.alloc_local((1,), "int32")
        size[0] = 0
        for c in T.serial(6):
            count[c] = points[c, 0]
            load[c] = 0
        for _j in T.serial(6):
            camera[0] = 0
            for c in T.serial(1, 6):
                if count[c] > count[camera[0]]:
                    camera[0] = c
            for level in T.serial(4):
                best[0] = 0
                for k in T.serial(1, 6):
                    if load[k] < load[best[0]]:
                        best[0] = k
                load[best[0]] += count[camera[0]] + (480 >> (2 * level))
                if worker == best[0]:
                    jobs[960 + size[0] * 2] = camera[0]
                    jobs[961 + size[0] * 2] = level
                    size[0] += 1
            count[camera[0]] = -1
        jobs[1023] = size[0]


@T.macro
def _partition(jobs, taps, points, cam, level, offset, block: int, n: int, quant, byte: bool, split: bool, cached: bool, p: int):
    """Build one-based bin lists. Each live sample has four words of metadata."""
    coords = T.view(points, dtype="float32")
    fields = T.view(taps, (block, 4))
    if cached:
        batch = T.alloc_shared((32, 4), "int32")
    coeff = T.view(taps, (block, 8), dtype="float16")
    heads = T.alloc_local((256,), "int32")
    key = T.alloc_shared((32,), "int32")
    pixel = T.alloc_shared((32,), "int32")
    point_ids = T.alloc_shared((32,), "int32")
    weights = T.alloc_shared((4, 32), "float32")
    edge = T.alloc_shared((64,), "float16")
    pair = T.view(weights, (128,))
    bits = T.view(edge, dtype="uint16")
    units = T.alloc_shared((64,), "int32")
    codes = T.alloc_shared((32,), "int32")
    size = T.alloc_local((1,), "int32")
    for i in T.vectorized(256):
        heads[i] = 0
    w = 176 >> level
    h = 64 >> level
    nx = 16 >> level
    if byte:
        # Convert two rows as one full half vector. The byte path
        # only uses the first row, so clear the second once per bin list.
        for j in T.Parallel(32):
            weights[1, j] = T.float32(0)
    for segment in T.serial(2 if split else 1):
        first = segment * (n // 2) + offset
        live = T.min(points[cam, segment] - offset, block)
        for group in T.serial(T.ceildiv(live, 32)):
            base = group * 32
            for lane in T.Parallel(32):
                index = 32 + first + base + lane
                x = coords[cam, index] * T.Cast("float32", w) - T.float32(0.5)
                y = coords[cam, index + n] * T.Cast("float32", h) - T.float32(0.5)
                left = T.min(w - 2, T.max(0, T.Cast("int32", x)))
                top = T.min(h - 2, T.max(0, T.Cast("int32", y)))
                # Exact floor(left / 11) for all image columns from 0 through 175.
                bx = (left * 1490) >> 14
                by = top >> 2
                key[lane] = bx + by * nx
                px = left - T.min(bx * 11, w - 12)
                py = top - T.min(by * 4, h - 5)
                pixel[lane] = px + py * 12
                dx = x - T.Cast("float32", left)
                dy = y - T.Cast("float32", top)
                one = T.float32(1)
                zero = T.float32(0)
                if byte:
                    # Round cumulative weights before differencing. Keep the
                    # endpoints ordered at ties. Edge attenuation is separate.
                    cx = T.min(one, T.max(zero, dx))
                    cy = T.min(one, T.max(zero, dy))
                    i1 = T.Cast("int32", (one - cy) * T.float32(254) + T.float32(0.5))
                    i0 = T.min(i1, T.Cast("int32", (one - cx) * (one - cy) * T.float32(254) + T.float32(0.5)))
                    i2 = T.max(i1, T.Cast("int32", (one - cx * cy) * T.float32(254) + T.float32(0.5)))
                    codes[lane] = i0 | ((i1 - i0) << 8) | ((i2 - i1) << 16) | ((254 - i2) << 24)
                    # The two weights along an axis sum to one in the
                    # interior and lose the distance outside at each edge.
                    weights[0, lane] = (one - T.abs(dx - cx)) * (one - T.abs(dy - cy)) * (quant[0, level] * T.float32(1 / 127))
                else:
                    l = T.max(zero, one - T.abs(dx))
                    r = T.max(zero, one - T.abs(one - dx))
                    t = T.max(zero, one - T.abs(dy))
                    b = T.max(zero, one - T.abs(one - dy))
                    weights[0, lane] = l * t
                    weights[1, lane] = r * t
                    weights[2, lane] = l * b
                    weights[3, lane] = r * b
            if byte:
                # A separate conversion keeps the 32-point arithmetic vectorized.
                for lane in T.Parallel(64):
                    edge[lane] = T.Cast("float16", pair[lane])
                for lane in T.Parallel(64):
                    units[lane] = T.Cast("int32", bits[lane])
            # Bring the indices into the worker cache in one vector.
            for lane in T.Parallel(32):
                point_ids[lane] = points[cam, 32 + first + base + lane + 2 * n]
            # Repeated keys must observe earlier updates in this same vector.
            for lane in T.serial(T.min(32, live - base)):
                pos = base + lane + segment * (n // 2)
                idx = key[lane]
                if byte:
                    key[lane] = heads[idx]
                else:
                    fields[pos, 0] = heads[idx] | (pixel[lane] << 16)
                    fields[pos, 1] = point_ids[lane]
                    for j in T.unroll(4):
                        coeff[pos, 4 + j] = T.Cast("float16", weights[j, lane])
                heads[idx] = pos + 1
            if cached:
                # A link needs 16 bits. The largest patch pixel fits six
                # bits and a detection or map row fits the remaining ten.
                # Count the query offset in groups of eight halves. Every
                # row starts at a register boundary, so the camera factor
                # needs only its register number. Both use the same lane.
                pitch = (p + 1) // 2 * 8
                for lane in T.Parallel(32):
                    row = point_ids[lane] >> 16
                    index = (point_ids[lane] & 65535) + level * p
                    key[lane] = key[lane] | (pixel[lane] << 16) | (row << 22)
                    units[lane] = (units[lane] & 65535) | (((index + cam * pitch) // 8) << 16)
                    point_ids[lane] = index + (row + 6) * pitch
                # Pack a whole vector group in local storage so the four
                # fields can be interleaved before the cached stores.
                for lane in T.serial(32):
                    batch[lane, 0] = key[lane]
                    batch[lane, 1] = point_ids[lane]
                    batch[lane, 2] = codes[lane]
                    batch[lane, 3] = units[lane]
                for j in T.Parallel(128):
                    fields[base + segment * (n // 2) + j // 4, j % 4] = batch[j // 4, j % 4]
            elif byte:
                for lane in T.Parallel(32):
                    key[lane] = key[lane] | (pixel[lane] << 16)
                # Write a full group of interleaved records. No padded
                # point is reachable from a bin head.
                for lane in T.serial(32):
                    pos = base + lane + segment * (n // 2)
                    fields[pos, 0] = key[lane]
                    fields[pos, 1] = point_ids[lane]
                    fields[pos, 2] = codes[lane]
                    fields[pos, 3] = units[lane]
    # Each bin owns an 11 by 4 interior and a one-pixel halo.
    level_start = T.if_then_else(level == 0, 0, T.if_then_else(level == 1, 11264, T.if_then_else(level == 2, 14080, 14784)))
    size[0] = 0
    for by in T.serial(h // 4):
        for bx in T.serial(nx):
            head = heads[by * nx + bx]
            if head != 0:
                origin = T.min(by * 4, h - 5) * w + T.min(bx * 11, w - 12)
                jobs[2 + 2 * size[0]] = cam * 14960 + level_start + origin
                jobs[3 + 2 * size[0]] = head
                size[0] += 1
    jobs[0] = size[0]


@T.macro
def _transfer_row(partial, worker, row, sums, load: bool):
    # Expose constant register offsets in both directions.
    for chunk in T.unroll(8, explicit=True):
        for lane in T.vectorized(32):
            j = chunk * 32 + lane
            if load:
                sums[j] = partial[worker, row, j]
            else:
                partial[worker, row, j] = sums[j]


@T.macro
def _apply(partial, worker, tile, patch, taps, block: int, entry, cam, level, p: int, packed, quant, byte: bool, reuse: bool, cached: bool):
    link = T.alloc_local((1,), "int32")
    records = T.view(taps, (block, 2), dtype="int64")
    # Each nonempty bin has a one-based head. Load the next record
    # while HVX processes this one. At the tail reread a valid record.
    current = T.alloc_local((2,), "int64")
    link[0] = entry
    if cached:
        current[0] = records[entry - 1, 0]
        current[1] = records[entry - 1, 1]
    if cached and reuse:
        # Map points often share an output row. Keep eight vectors live
        # until the next row, preserving the order within every bin.
        while link[0] != 0:
            _walk(partial, worker, tile, patch, records, block, entry, cam, level, p, packed, quant, byte, reuse, cached, current, link)
    else:
        _walk(partial, worker, tile, patch, records, block, entry, cam, level, p, packed, quant, byte, reuse, cached, current, link)


@T.macro
def _walk(
    partial,
    worker,
    tile,
    patch,
    records,
    block: int,
    entry,
    cam,
    level,
    p: int,
    packed,
    quant,
    byte: bool,
    reuse: bool,
    cached: bool,
    current,
    link,
):
    # Each link carries two adjacent 64-bit fields. Both formats use
    # the low 16 bits of the first word for the one-based previous link.
    pixels = T.view(tile, (2, 60, 256))
    if cached:
        factors = T.view(packed, (packed.shape[0] * packed.shape[1],))
    pos = T.alloc_local((1,), "int32")
    pixel = T.alloc_local((1,), "int32")
    row = T.alloc_local((1,), "int32")
    index = T.alloc_local((1,), "int32")
    sums = T.alloc_local((256,), "float32")
    previous = T.alloc_local((1,), "int32")
    if reuse and not cached:
        previous[0] = -1
    if cached and reuse:
        row[0] = T.Cast("int32", current[0] >> 22) & 1023
        _transfer_row(partial, worker, row[0], sums, True)
    while link[0] != 0 and (not cached or not reuse or row[0] == (T.Cast("int32", current[0] >> 22) & 1023)):
        if not cached:
            pos[0] = link[0] - 1
            current[0] = records[pos[0], 0]
            current[1] = records[pos[0], 1]
        address = current[0]
        data = current[1]
        link[0] = T.Cast("int32", address) & 65535
        if cached:
            pos[0] = T.if_then_else(link[0] > 0, link[0], entry) - 1
            if reuse:
                # The one-based link and head already imply this range.
                # Making it explicit avoids two guarded loads in the hot loop.
                at = T.min(block - 1, T.max(0, pos[0]))
                current[0] = records[at, 0]
                current[1] = records[at, 1]
            else:
                current[0] = records[pos[0], 0]
                current[1] = records[pos[0], 1]
            pixel[0] = T.Cast("int32", address >> 16) & 63
            if not reuse:
                row[0] = T.Cast("int32", address >> 22) & 1023
            index[0] = T.Cast("int32", data >> 48) & 65535
        else:
            pixel[0] = T.Cast("int32", address >> 16) & 65535
            row[0] = T.Cast("int32", address >> 48)
            # Keep the stride of eight visible at both factor loads. Each
            # repeated window then fits inside one aligned register.
            index[0] = level * p + (T.Cast("int32", address >> 32) & 65535)
        if byte:
            if reuse and not cached:  # noqa: SIM102 - select the schedule at compile time
                # Consecutive records often update the same query.
                if previous[0] != row[0]:
                    if previous[0] >= 0:
                        _transfer_row(partial, worker, previous[0], sums, False)
                    previous[0] = row[0]
                    _transfer_row(partial, worker, previous[0], sums, True)
            code = T.Cast("int32", data)
            c0 = T.Cast("uint16", code & 255)
            c1 = T.Cast("uint16", (code >> 8) & 255)
            c2 = T.Cast("uint16", (code >> 16) & 255)
            c3 = T.Cast("uint16", (code >> 24) & 255)
            zero = T.Cast("int16", quant[1, level] * T.float32(127))
            unit = T.reinterpret(T.Cast("uint16", data >> 32), "float16")
            for part in T.unroll(2, explicit=True):
                for channel in T.Parallel(128):
                    j = part * 128 + channel
                    x0 = T.Cast("uint16", pixels[patch, pixel[0], j]) * c0
                    x1 = T.Cast("uint16", pixels[patch, pixel[0] + 1, j]) * c1
                    x2 = T.Cast("uint16", pixels[patch, pixel[0] + 12, j]) * c2
                    x3 = T.Cast("uint16", pixels[patch, pixel[0] + 13, j]) * c3
                    # Coefficients sum to 254. Round the unsigned sum up
                    # when halving it. Both terms then fit signed halfwords.
                    total = x0 + x1 + x2 + x3
                    half = T.Cast("int16", (total >> T.uint16(1)) + (total & T.uint16(1)))
                    x = T.Cast("float16", half - zero)
                    k = index[0] * 8 + j // 32
                    if cached:
                        group = T.Cast("int32", address >> 32)
                        camera = index[0] * 64 + (group % 8) * 8 + j // 32
                        scale = factors[camera] * factors[group * 8 + j // 32] * unit
                    else:
                        scale = packed[cam, k] * packed[row[0] + 6, k] * unit
                    update = T.Cast("float32", x) * T.Cast("float32", scale)
                    if reuse:
                        sums[j] += update
                    else:
                        partial[worker, row[0], j] += update
        else:
            a = T.reinterpret(T.Cast("uint16", data >> 0), "float16")
            b = T.reinterpret(T.Cast("uint16", data >> 16), "float16")
            c = T.reinterpret(T.Cast("uint16", data >> 32), "float16")
            d = T.reinterpret(T.Cast("uint16", data >> 48), "float16")
            for j in T.Parallel(256):
                x = pixels[patch, pixel[0], j] * a + pixels[patch, pixel[0] + 1, j] * b
                y = pixels[patch, pixel[0] + 12, j] * c + pixels[patch, pixel[0] + 13, j] * d
                k = index[0] * 8 + j // 32
                scale = packed[cam, k] * packed[row[0] + 6, k]
                partial[worker, row[0], j] += T.Cast("float32", x + y) * T.Cast("float32", scale)
    if cached and reuse:
        _transfer_row(partial, worker, row[0], sums, False)
    if reuse and not cached:  # noqa: SIM102 - select the schedule at compile time
        if previous[0] >= 0:
            _transfer_row(partial, worker, previous[0], sums, False)


@T.macro
def _combine(out, partial, rows: int, worker, workers: int):
    for i in T.serial((rows + workers - 1) // workers):
        r = worker + i * workers
        if r < rows:
            for j in T.Parallel(256):
                x = (partial[0, r, j] + partial[1, r, j]) + partial[2, r, j] + partial[3, r, j]
                if workers == 6:
                    out[r, j] = (x + partial[4, r, j] + partial[5, r, j]) * T.float32(1 / 16384)
                else:
                    out[r, j] = x * T.float32(1 / 16384)


def _sampler(rows, workers, byte, cached, project, *, q10=False):
    if not (project and cached and (detection_stripe(rows, workers) or (rows in (64, 80) and workers == 4))) and (
        rows not in (900, 100) or workers not in (4, 6)
    ):
        raise ValueError("Expected box or line queries on four or six workers")
    lines = rows in (100, 80, 64)
    p = 300 if lines else 13
    # Both halves of a split camera own aligned 32-point vectors.
    # Rounding only to 32 loses a final vector on 288/312 stripes.
    multiple = 64 if byte and workers == 4 else 32
    n = (rows * p + multiple - 1) // multiple * multiple
    height = 5
    width = 12

    # Bound the private record array on six workers. A very dense
    # camera drains in batches of whole vectors, with no visibility cap.
    block = n if workers == 4 else ((n + 63) // 64) * 32
    dtype = "uint8" if byte else "float16"
    pending = 1 if byte else height
    split = byte and workers == 4
    # The unrolled row update spills six of eight vectors on v79.
    # Cached detection has short runs and is faster updating VTCM directly.
    reuse = split and (not cached or lines) and current_environment().get("HEXAGON_DSP_ARCH") == "v73"
    raw = project
    planar = project and lines
    use_mask = cached and current_environment().get("HEXAGON_DSP_ARCH") == "v73"

    # Every camera and level starts on a row boundary for this pitch.
    # Expose the static row stride to the 2D DMA descriptor.
    @T.macro
    def patch(image, tile, index, origin, pitch):
        src = T.view(image, (89760 // pitch, pitch * 256))
        dst = T.view(tile, (2, height, width * 256))
        top = T.max(0, T.min(89760 // pitch - height, origin // pitch))
        left = T.min(pitch - width, origin % pitch) * 256
        T.dma_copy(src[top : top + height, left : left + width * 256], dst[index, :, :])

    @T.macro
    def sample(worker, image, xyz, logits, proj, out, quant, bias, partial, points, scratch, packed):
        if cached:
            # Scalar reads of the count and each patch descriptor would
            # stall on VTCM. Keep them with the worker's bin heads.
            jobs = T.alloc_local((1024,), "int32")
        else:
            jobs = T.alloc_shared((1024,), "int32")
        tile = T.alloc_shared((2, height, width, 256), dtype)
        if cached:
            # The scalar walk benefits from L1. Each worker only touches
            # its own region, reused across all its camera/level jobs.
            taps = T.make_tensor_from_addr(T.address_of(scratch[worker, 0]), (block * 4,), "int32")
            q = T.alloc_shared(((p + 1) // 2 * 2, 32), "float32")
        else:
            taps = T.alloc_shared((block * 4,), "int32")
            q = T.view(taps, (block * 4 // 32, 32), dtype="float32")
        table = T.view(points, (6 * (n * 3 + 32) // 32, 32), dtype="float32")
        _camera_table(table, logits, bias, rows, p, worker, workers, raw, q10)
        T.sync_grid()
        _factors(packed, table, q, logits, rows, p, worker, workers, bias, raw, q10)
        T.sync_grid()
        _visible(points, xyz, proj, rows, p, n, split, worker, workers, planar, use_mask)
        for r, j in T.Parallel(rows, 256):
            partial[worker, r, j] = T.float32(0)
        T.sync_grid()
        _assign(jobs, points, worker, workers)
        for t in T.serial(jobs[1023]):
            cam = jobs[960 + t * 2]
            level = jobs[961 + t * 2]
            for part in T.serial(1 if split else T.ceildiv(points[cam, 0], block)):
                _partition(jobs, taps, points, cam, level, part * block, block, n, quant, byte, split, cached, p)
                # Each 11 x 4 bin owns a 12 x 5 patch including its halo.
                # Byte rows fit a single strided transfer even at P2.
                # The P2 half stride exceeds the v73 descriptor field.
                for i in T.serial(jobs[0] + 1):
                    if i < jobs[0]:
                        origin = jobs[i * 2 + 2]
                        if byte:
                            if level == 0:
                                patch(image, tile, i % 2, origin, 176)
                            elif level == 1:
                                patch(image, tile, i % 2, origin, 88)
                            elif level == 2:
                                patch(image, tile, i % 2, origin, 44)
                            else:
                                patch(image, tile, i % 2, origin, 22)
                        else:
                            for j in T.serial(height):
                                at = T.max(0, T.min(89760 - width, origin + j * (176 >> level)))
                                T.dma_copy(image[at : at + width, :], tile[i % 2, j, :, :])
                    if i < jobs[0]:
                        T.dma_wait(pending)
                    else:
                        T.dma_wait()
                    if i > 0:
                        _apply(
                            partial,
                            worker,
                            tile,
                            (i - 1) % 2,
                            taps,
                            block,
                            jobs[(i - 1) * 2 + 3],
                            cam,
                            level,
                            p,
                            packed,
                            quant,
                            byte,
                            reuse,
                            cached,
                        )
        T.sync_grid()
        _combine(out, partial, rows, worker, workers)

    if project:
        ch, shape, a = (11, (7, 3), 64) if not lines else (40, (5,), 640)

        @T.prim_func
        def projected(
            image: T.Tensor((89760, 256), "uint8"),
            x: T.Tensor((rows, 256), "float32"),
            pos: T.Tensor((rows, 256), "float32"),
            proj: T.Tensor((6, 4, 4), "float32"),
            out: T.Tensor((rows, 256), "float32"),
            bias: T.Tensor((p * 32,), "float32"),
            quant: T.Tensor((2, 4), "float32"),
            scratch: T.Tensor((workers, block * 4), "int32"),
            cam: T.Tensor((6, 256), "float32"),
            anchor: T.Tensor((rows, ch), "float32"),
            prior: T.Tensor(shape, "float32"),
            offsets: T.Tensor((a * 256,), "float16"),
            offset_bias: T.Tensor((a,), "float32"),
            panels: T.Tensor((((p + 1) // 2 * 64) * 256,), "float16"),
        ):
            T.annotate_pass_configs({"tl.enable_fast_math": q10, "tl.hexagon_exp2_q10": q10})
            with T.Kernel(workers, num_workers=workers) as worker:
                T.annotate_dma_only(image, offsets, panels)
                partial = T.alloc_global((workers, rows, 256), "float32", scope="global.vtcm")
                points = T.alloc_global((6, n * 3 + 32), "int32", scope="global.vtcm")
                xyz = T.alloc_global((3, n) if planar else (rows, p * 3), "float32", scope="global.vtcm")
                packed = T.alloc_global((rows + 6, (p + 1) // 2 * 64), "float16", scope="global.vtcm")
                _sampling_projection(worker, xyz, x, offsets, offset_bias, anchor, prior, panels, packed, pos, cam, rows)
                sample(worker, image, xyz, packed, proj, out, quant, bias, partial, points, scratch, packed)

        return projected

    @T.macro
    def run(image, xyz, weight, proj, out, quant, bias, scratch):
        with T.Kernel(workers, num_workers=workers) as worker:
            T.annotate_dma_only(image)
            partial = T.alloc_global((workers, rows, 256), "float32", scope="global.vtcm")
            points = T.alloc_global((6, n * 3 + 32), "int32", scope="global.vtcm")
            packed = T.alloc_global((rows + 6, (p + 1) // 2 * 64), "float16", scope="global.vtcm")
            sample(worker, image, xyz, weight, proj, out, quant, bias, partial, points, scratch, packed)

    if cached:

        @T.prim_func
        def fixed(
            image: T.Tensor((89760, 256), "uint8"),
            xyz: T.Tensor((rows, p, 3), "float32"),
            logits: T.Tensor((rows + 6, p * 32), "float32"),
            proj: T.Tensor((6, 4, 4), "float32"),
            out: T.Tensor((rows, 256), "float32"),
            bias: T.Tensor((p * 32,), "float32"),
            quant: T.Tensor((2, 4), "float32"),
            scratch: T.Tensor((workers, block * 4), "int32"),
        ):
            run(image, xyz, logits, proj, out, quant, bias, scratch)

        return fixed

    if byte:

        @T.prim_func
        def bytes_with_logits(
            image: T.Tensor((89760, 256), "uint8"),
            xyz: T.Tensor((rows, p, 3), "float32"),
            logits: T.Tensor((rows + 6, p * 32), "float32"),
            proj: T.Tensor((6, 4, 4), "float32"),
            out: T.Tensor((rows, 256), "float32"),
            bias: T.Tensor((p * 32,), "float32"),
            quant: T.Tensor((2, 4), "float32"),
        ):
            run(image, xyz, logits, proj, out, quant, bias, proj)

        return bytes_with_logits

    @T.prim_func
    def with_logits(
        image: T.Tensor((89760, 256), "float16"),
        xyz: T.Tensor((rows, p, 3), "float32"),
        logits: T.Tensor((rows + 6, p * 32), "float32"),
        proj: T.Tensor((6, 4, 4), "float32"),
        out: T.Tensor((rows, 256), "float32"),
        bias: T.Tensor((p * 32,), "float32"),
    ):
        run(image, xyz, logits, proj, out, proj, bias, proj)

    return with_logits


def cached_byte_sampler(rows, project, workers):
    """Use a private, cacheable record array per worker on the four-worker byte path."""
    if workers != 4 or (not project and rows != 900):
        raise ValueError("Expected four workers and precomputed inputs only for detection")
    q10 = rows in (100, 80, 64) and q10_attention(workers)
    return _sampler(rows, workers, True, True, project, q10=q10)


def fused_sampler(rows=900, workers=4, *, byte=False):
    """Sample all rows from an aligned DMA-only pyramid.

    The packed image uses six consecutive P2..P5 pyramids, 256 channels per
    pixel. Use FP32 logits for the queries followed by the six cameras.
    Append their FP32 bias after the output, before the optional (2,4) array
    of per-level scales and zero points for unsigned byte features.
    The image must be visible in DDR before invoking this kernel.
    The byte path keeps the four corners in their original format and
    uses unsigned interpolation coefficients summing to 254.
    """
    return _sampler(rows, workers, byte, False, False)


def fused_byte_sampler(rows=900, workers=4):
    return fused_sampler(rows, workers, byte=True)
