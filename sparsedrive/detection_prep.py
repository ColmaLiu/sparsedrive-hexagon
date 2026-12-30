"""Prepare camera and temporal inputs on the map DSP during detection round zero."""

from tilelang.hexagon import language as T

from .dense import anchor_embedding
from .geometry import embed_rows
from .projection import rows_kernel
from .resident import Schedule, Tensor, align

# The previous anchors occupy a separately aligned interval of the state
# arena. Keep an independent DMA copy of that interval for each generation.
ANCHORS = align(600 * 11 * 4)
CAMERAS = 5 * 6 * 256 * 4
PACKET = CAMERAS + ANCHORS + 600 * 256 * 4


def _relay(send, size, workers):
    # Both packet sizes are multiples of three 128-byte lines.
    if size % (3 * 128):
        raise ValueError("Expected three aligned stripes")
    width = size // (3 * 4)

    @T.prim_func
    def relay(dst: T.Tensor((3, width), "float32"), src: T.Tensor((3, width), "float32")):
        with T.Kernel(3, num_workers=3) as w:
            tile = T.alloc_shared((width,), "float32", align=128)
            if send:
                T.annotate_dma_only(dst)
                for j in T.Parallel(width):
                    tile[j] = src[w, j]
                T.dma_copy(tile, dst[w, :])
                T.dma_wait(0)
            else:
                T.annotate_dma_only(src)
                T.dma_copy(src[w, :], tile)
                T.dma_wait(0)
                for j in T.Parallel(width):
                    dst[w, j] = tile[j]

    return relay


def _packet(pool, size=PACKET, offset=0):
    return Tensor(1, size // 4, pool=pool, offset=offset)


def _split(graph, warm, local_layers=0):
    """Keep existing workspace offsets and all exported tensors on their original lanes."""
    det, peer = Schedule(graph.p), Schedule(graph.p)
    old, new = graph.p.state["det.anchor"]
    if old.size != 600 * 11 * 4 or new.size != old.size:
        raise ValueError("Unexpected anchor bank")
    replacements = {}
    first = graph.calls[: graph.ends[0]]
    if warm:
        # Reproduce the two initial operations using the peer's own state
        # and scratch. Reserve one slice for each of their outputs.
        peer.call((_relay, False, ANCHORS), 0, _packet("prior_anchors", ANCHORS), _packet("anchor_in", ANCHORS))
        inputs = {old: Tensor(old.rows, old.cols, pool="prior_anchors")}
        start = CAMERAS
        for (tag, key, args), fn in zip(first[:2], (rows_kernel, anchor_embedding), strict=True):
            out = args[0]
            if tag != "det.initial" or out.pool != "work" or key != (fn,):
                raise ValueError("Expected warp and anchor embedding")
            inputs[out] = Tensor(out.rows, out.cols, pool="prepared", offset=start)
            replacements[out] = Tensor(out.rows, out.cols, pool="local_prep", offset=start)
            peer.calls.append((tag, key, tuple(inputs.get(x, x) for x in args)))
            start += align(out.size)
        if start != PACKET:
            raise ValueError("Unexpected preparation packet size")
        first = first[2:]

    # The first update, selection and feature insert do not need the
    # transformed anchors. Wait just before the first dependent insert.
    split = next((i for i, (_, _, args) in enumerate(first) if any(x in replacements for x in args)), len(first))
    det.calls.extend(first[:split])
    det.split()
    # When the map side also runs its first sampler, detection has room
    # to prepare the early camera projections before this join.
    local = local_layers * (CAMERAS // 5)
    size = PACKET - local
    det.call((_relay, False, size), 0, _packet("local_prep", size, local), _packet("prep_packet", size))
    for tag, key, args in first[split:]:
        det.calls.append((tag, key, tuple(replacements.get(x, x) for x in args)))

    early = Schedule(graph.p)
    for i in range(1, 6):
        cameras = 0
        for tag, key, args in graph.calls[graph.ends[i - 1] : graph.ends[i]]:
            if key == (embed_rows, 16):
                out, camera, *params = args
                if camera is not graph.p.camera or out.size * 5 != CAMERAS:
                    raise ValueError("Expected six camera rows")
                offset = (i - 1) * out.size
                replacements[out] = Tensor(6, 256, pool="local_prep", offset=offset)
                if i <= local_layers:
                    early.call(key, 0, replacements[out], camera, *params)
                else:
                    peer.call(key, 0, Tensor(6, 256, pool="prepared", offset=offset), camera, *params)
                cameras += 1
                if i == 3:
                    # Between the third self-attention and its sampler.
                    det.split()
            else:
                det.calls.append((tag, key, tuple(replacements.get(x, x) for x in args)))
        if cameras != 1:
            raise ValueError("Expected one camera projection per layer")
    if early.calls:
        det.calls[:0] = early.calls
        det.ends = [end + len(early.calls) for end in det.ends]
    peer.call((_relay, True, size), 0, _packet("prep_packet", size), _packet("prepared", size, local))
    det.call((_relay, True, ANCHORS), 0, _packet("anchor_out", ANCHORS), _packet("new", ANCHORS, new.offset))
    det.split()
    return det, peer


class DetectionPrep:
    def __init__(self, graphs, *, split=False, local_layers=3):
        cold, warm = graphs
        self.rounds = (_split(cold, False), _split(warm, True, local_layers if split else 0))

    @staticmethod
    def bind(ex):
        allocate = ex.session.buffer
        ex.buffers.update(
            prior_anchors=allocate(ANCHORS, processes=[1]),
            anchor_in=allocate(ANCHORS),
            anchor_out=allocate(ANCHORS),
            prepared=allocate(PACKET, processes=[1]),
            prep_packet=allocate(PACKET),
            local_prep=allocate(PACKET, processes=[0]),
        )

    @staticmethod
    def advance(ex):
        # Commit both copies together. A failed frame only touched anchor_out.
        b = ex.buffers
        b["anchor_in"], b["anchor_out"] = b["anchor_out"], b["anchor_in"]
