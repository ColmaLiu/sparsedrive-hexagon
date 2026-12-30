"""Move aligned lines between private cached arrays through DMA-only DDR."""

from dataclasses import replace

from tilelang.hexagon import language as T

from .motion_history import PADDED
from .resident import align


CHUNK = 16384
PACKETS = 288


def restore_features(workers, *, objects=900):
    # Both domains have the previous history and current detections.
    # Rebuild just the peer's rows, preserving the final ego vector.
    @T.prim_func
    def restore(
        out: T.Tensor((4 * (objects + 1), 256), "float32"),
        old: T.Tensor((4 * (objects + 1), 256), "float32"),
        tracks: T.Tensor((objects + 1, 4), "int32"),
        current: T.Tensor((objects, 256), "float32"),
        selection: T.Tensor((PADDED,), "int32"),
        side: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as wk:
            first = T.if_then_else(side == 0, selection[901], 0)
            stop = T.if_then_else(side == 0, objects + 1, selection[901])
            source = T.alloc_local((1,), "int32")
            for tile in T.serial(T.ceildiv(stop - first, workers)):
                r = first + tile * workers + wk
                if r < stop:
                    source[0] = tracks[r, 3]
                    if source[0] < 0:
                        for j in T.unroll(3):
                            for k in T.Parallel(256):
                                out[4 * r + j, k] = T.float32(0)
                    else:
                        for j in T.unroll(3):
                            for k in T.Parallel(256):
                                out[4 * r + j, k] = old[4 * source[0] + j + 1, k]
                    if r < objects:
                        for k in T.Parallel(256):
                            out[4 * r + 3, k] = current[r, k]

    return restore


def restore_compact(workers):
    return restore_features(workers, objects=600)


def relay(send, workers, *, capacity=PACKETS):
    # Sizes are in bytes. A cut of zero transfers the entire interval.
    # Otherwise select one side of the motion split, at a multiple of
    # 16 rows so even the 24-byte logits start on a whole cache line.
    chunk = CHUNK

    @T.prim_func
    def move(
        local: T.Tensor((128,), "uint8"),
        remote: T.Tensor((capacity, chunk), "uint8"),
        selection: T.Tensor((PADDED,), "int32"),
        base: T.int32,
        size: T.int32,
        stride: T.int32,
        side: T.int32,
    ):
        # The packet and the local interval are guarded outside the line loop.
        T.annotate_pass_configs({"tl.disable_safe_memory_legalize": True})
        with T.Kernel(workers, num_workers=workers) as w:
            T.annotate_dma_only(remote)
            data = T.make_tensor_from_addr(local.data, (size,), "uint8")
            tile = T.alloc_shared((chunk,), "uint8", align=128)
            cut = T.alloc_local((1,), "int32")
            cut[0] = 0
            if stride != 0:
                cut[0] = T.max(0, T.min(size, selection[901] * stride))
            first = T.if_then_else(side == 0, 0, cut[0])
            end = T.if_then_else(side == 0 and stride != 0, cut[0], size)
            for i in T.serial(T.ceildiv(end - first, workers * chunk)):
                pos = first + (i * workers + w) * chunk
                packet = base + i * workers + w
                if pos < end and packet >= 0 and packet < capacity:
                    n = T.min(chunk, end - pos)
                    if send:
                        for j in T.serial(n // 128):
                            for k in T.Parallel(128):
                                tile[j * 128 + k] = data[pos + j * 128 + k]
                        for j in T.serial(n // 128, chunk // 128):
                            for k in T.Parallel(128):
                                tile[j * 128 + k] = T.uint8(0)
                        T.dma_copy(tile, remote[packet, :])
                    else:
                        T.dma_copy(remote[packet, :], tile)
                        T.dma_wait(0)
                        for j in T.serial(n // 128):
                            for k in T.Parallel(128):
                                data[pos + j * 128 + k] = tile[j * 128 + k]

                T.dma_wait(0)

    return move


def metadata_in(workers):
    @T.prim_func
    def ingress(src: T.Tensor((512,), "uint8"), dst: T.Tensor((512,), "uint8")):
        with T.Kernel(1, num_workers=1):
            T.annotate_dma_only(src)
            tile = T.alloc_shared((512,), "uint8")
            T.dma_copy(src, tile)
            T.dma_wait(0)
            for i in T.Parallel(512):
                dst[i] = tile[i]

    return ingress


def decoded_out(nbytes, workers):
    half = nbytes // 2

    @T.prim_func
    def egress(src: T.Tensor((nbytes,), "uint8"), dst: T.Tensor((nbytes,), "uint8")):
        with T.Kernel(2, num_workers=2) as w:
            T.annotate_dma_only(dst)
            tile = T.alloc_shared((half,), "uint8")
            for i in T.serial(half // 128):
                for j in T.Parallel(128):
                    tile[i * 128 + j] = src[w * half + i * 128 + j]
            T.dma_copy(tile, dst[w * half : w * half + half])
            T.dma_wait(0)

    return egress


class Transfers:
    """Only DMA sees the shared packets. Each join completes both sends
    before either receive. The joint sends use separate packets because
    the two lanes may finish their perception receives at different times.
    """

    def __init__(self, p, mask, decoded):
        self.mask = mask
        self.begin = decoded["rank"].offset
        last = decoded["chosen"]
        self.nbytes = last.offset + align(last.size) - self.begin
        # Objects and trajectories precede the independent map and plan records.
        split = decoded["lines"].offset - self.begin
        self.spans = ((0, split), (split, self.nbytes - split))
        if any(size <= 0 or size % 256 for _, size in self.spans) or p.sizes["input"] != 512:
            raise ValueError("Unexpected I/O layout")
        self.rebuild = restore_compact if p.exports["det.instance_feature"].rows == 600 else restore_features
        p.kernels.update({(self.rebuild,): 0, (metadata_in,): 1, (relay, True): 1, (relay, False): 0})
        for _, size in self.spans:
            p.kernels[decoded_out, size] = 1

    def bind(self, ex, encoder):
        self.ex = ex
        s = ex.session
        self.private = {k: s.buffer(ex.buffers[k].nbytes, processes=[1]) for k in ("input", "outputs", "old", "new")}
        self.packets = {(lane, joint): s.buffer(PACKETS * CHUNK, dma_only=True) for lane in range(2) for joint in (False, True)}
        self.readback = s.buffer(self.nbytes, dma_only=True)
        self.meta = encoder.rgb.at(encoder.rgb.nbytes - 512, 512)
        self.history_start = ex.p.state["tracks"][0].offset
        return self

    def advance(self):
        b = self.private
        b["new"], b["old"] = b["old"], b["new"]

    def peer(self, x):
        # Earlier state holds the two branch-local banks and ego status.
        if x.pool == "outputs" and x.offset == self.ex.p.exports["joint.1.status.0"].offset:
            # This diagnostic output has only one producer and no DSP consumer.
            return self.ex.bind(x)
        if x.pool in ("input", "outputs") or (x.pool in ("old", "new") and x.offset >= self.history_start):
            return self.private[x.pool].at(x.offset, x.size)
        return self.ex.bind(x)

    def ingress(self, lane):
        dst = (self.private if lane else self.ex.buffers)["input"]
        return self.ex.kernels[metadata_in,], lane, (self.meta, dst)

    def egress(self, lane):
        start, size = self.spans[lane]
        src = (self.private if lane else self.ex.buffers)["outputs"].at(self.begin + start, size)
        return self.ex.kernels[decoded_out, size], lane, (src, self.readback.at(start, size))

    def restore(self, lane):
        p = self.ex.p
        old, new = p.state["features"]
        args = (new, old, p.state["tracks"][1], p.exports["det.instance_feature"], self.mask)
        bind = self.peer if lane else self.ex.bind
        return self.ex.kernels[self.rebuild,], lane, (*map(bind, args), lane)

    def ranges(self, source, joint, split=False):
        t = self.ex.p.exports
        if not joint:
            if source == 0:
                if split:
                    yield t["det.instance_id"], t["det.instance_id"], 0
                else:
                    yield t["det.prediction.5"], t["det.classification.5"], 0
                    yield t["det.instance_feature"], t["det.instance_id"], 0
                yield self.mask, self.mask, 0
            else:
                yield t["map.prediction.5"], t["map.anchor_embed"], 0
                yield t["motion.ego"], t["motion.pos"], 0
            return

        for key, stride in (("tracks", 16), ("boxes", 176)):
            x = self.ex.p.state[key][1]
            yield x, x, stride
        # Trajectory integration and collision testing both need the motion rows.
        for key, stride in (("classification", 24), ("prediction", 576)):
            x = t[f"joint.0.{key}.0"]
            yield x, x, stride
        if source:
            # finish_selected replaces the last ego vector after attention.
            features = self.ex.p.state["features"][1]
            ego = replace(features, rows=1, offset=features.offset + features.size - features.cols * 4)
            yield ego, ego, 0
            yield t["joint.1.classification.0"], t["joint.1.prediction.0"], 0

    def exchange(self, lane, *, send, joint, split=False):
        source = lane if send else 1 - lane
        local = self.private if lane else self.ex.buffers
        mask = local["outputs"].at(self.mask.offset, self.mask.size)
        base = 0
        for a, b, stride in self.ranges(source, joint, split):
            size = b.offset + align(b.size) - a.offset
            if size <= 0 or a.pool != b.pool or (stride * 16) % 128:
                raise ValueError("Invalid exchange interval")
            buf = local[a.pool].at(a.offset, size)
            args = (buf, self.packets[source, joint], mask, base, size, stride, source)
            base += (size + CHUNK - 1) // CHUNK
            if base > PACKETS:
                raise ValueError("Insufficient packet storage")
            yield self.ex.kernels[relay, send], lane, args
