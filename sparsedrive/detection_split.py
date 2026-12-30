"""Share detection queries with the map lane after its last refinement."""

from dataclasses import replace

from tilelang.hexagon import language as T

from .attention_fused import detection_attention, detection_queries, selected_queries
from .decode import _object_keys, _rank
from .detection_rows import SLOTS
from .common import top_probabilities
from .projection import _assign_ids, _select
from .refinement import fused_update
from .resident import Schedule, Tensor, align
from .sampler import cached_byte_sampler
from .transfers import CHUNK, PACKETS, relay


def _relay_half(send, workers):
    return relay(send, workers, capacity=PACKETS // 2)


def check_packets(kernels, items):
    """Check bound DMA ranges including key preload and motion relays.

    A sender may overwrite a packet only after the join following its
    receive. A continuation has no join. Both sides must agree on the
    transmitted range and the optional row split.
    """
    direction = {kernels[fn, send]: send for fn in (relay, _relay_half) for send in (False, True)}
    pending, sent, received = set(), set(), set()
    for item in items:
        for kernel, lane, args in (*item.left, *item.right):
            if kernel not in direction:
                continue
            local, packet, _, base, size, stride, source = args
            start = packet.offset + base * CHUNK
            end = start + ((size + CHUNK - 1) // CHUNK) * CHUNK
            if (
                not packet.dma_only
                or base < 0
                or not 0 < size <= align(local.nbytes)
                or size % 128
                or end > packet.offset + packet.nbytes
                or source not in (0, 1)
                or stride < 0
            ):
                raise ValueError("Invalid packet bounds")
            key = packet.id, start, end, size, stride, source
            if direction[kernel]:
                if lane != source or any(packet.id == buf and start < b and a < end for buf, a, b, *_ in pending | sent):
                    raise ValueError("Overwriting a live packet")
                sent.add(key)
            elif lane == source or key in received or key not in pending:
                raise ValueError("Missing packet")
            else:
                received.add(key)
        if item.join:
            if pending != received:
                raise ValueError("Unconsumed packet")
            pending, sent, received = sent, set(), set()
    if pending or sent or received:
        raise ValueError("Incomplete packet exchange")


def _order(workers):
    # Cache order includes the decayed prior score. Motion uses only the
    # current logits and quality. The heaps do not depend on one another.
    @T.prim_func
    def order(
        keep: T.Tensor((1500,), "float32"),
        ids: T.Tensor((901,), "int32"),
        decoded: T.Tensor((300, 5), "float32"),
        mask: T.Tensor((928,), "int32"),
        scores: T.Tensor((900, 10), "float32"),
        quality: T.Tensor((900, 2), "float32"),
        old: T.Tensor((1201,), "float32"),
        pose: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as w:
            if w == 0:
                _select(keep, scores, old, pose, 900, 10, 600, True, radix=True)
            if w == 1:
                _assign_ids(ids, old, pose, 900, 600)
                _rank(decoded, scores, quality, ids, mask)
            if w == 2:
                _object_keys(mask, scores)

    return order


def _selected_order(workers):
    """The 600 survivors all enter the cache. Keep original IDs and tie order."""

    @T.prim_func
    def order(
        keep: T.Tensor((1500,), "float32"),
        ids: T.Tensor((901,), "int32"),
        decoded: T.Tensor((300, 5), "float32"),
        mask: T.Tensor((928,), "int32"),
        scores: T.Tensor((900, 10), "float32"),
        quality: T.Tensor((900, 2), "float32"),
        old: T.Tensor((1201,), "float32"),
        pose: T.Tensor((32,), "float32"),
        slots: T.Tensor((SLOTS,), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as w:
            if w == 0:
                values = T.alloc_local((600,), "float32")
                order = T.alloc_local((600,), "int32")
                ranked = T.alloc_local((600,), "int32")
                index = T.view(keep, dtype="int32")
                for i in T.serial(600):
                    r = T.Cast("int32", slots[i])
                    values[i] = scores[r, 0]
                    for j in T.unroll(1, 10):
                        values[i] = T.max(values[i], scores[r, j])
                    values[i] = T.sigmoid(values[i])
                    if r < 600 and pose[18] != 0:
                        values[i] = T.max(values[i], old[r] * T.float32(0.6))
                    keep[600 + r] = values[i]
                top_probabilities(values, order, ranked, 600, 600)
                for i in T.serial(600):
                    index[i] = T.Cast("int32", slots[ranked[i]])
            if w == 1:
                # Allocate IDs for the original slots even when their
                # confidence is suppressed, including the next-ID counter.
                _assign_ids(ids, old, pose, 900, 600)
                _rank(decoded, scores, quality, ids, mask)
            if w == 2:
                _object_keys(mask, scores)

    return order


def _slice(x, start, rows):
    offset = start * x.cols * 4
    if x.rows not in (600, 900) or x.dtype != "f" or offset % 128 or start + rows > x.rows:
        raise ValueError("Expected a line-aligned detection interval")
    return replace(x, offset=x.offset + offset, rows=rows)


def _stripe(graph, call, lane, cut):
    """Keep complete key and value banks on each lane. Only queries are sliced."""
    tag, key, original = call
    args = list(original)
    fn = key[0]
    total = args[1].rows
    start, rows = (cut, total - cut) if lane else (0, cut)
    if fn in (detection_attention, selected_queries):
        key = (selected_queries if fn == selected_queries else detection_queries, *key[1:3], rows)
        indices = (0, 1, 2)
        if lane and args[3].pool == "old":
            args[3] = replace(args[3], pool="peer_keys", offset=0)
    elif fn == cached_byte_sampler:
        key = (fn, rows, True)
        indices = (1, 2, 4, 9)
        if lane:
            # The camera rows originated on this lane in the preparation call.
            args[8] = replace(args[8], pool="prepared")
    elif fn == fused_update:
        key = (fn, rows, key[2])
        indices = (0, 1, 2, 11, 12, 13, 14, 15, 22)
    else:
        raise ValueError(f"Unexpected operation in split detection layers {tag}")
    for j in indices:
        args[j] = _slice(args[j], start, rows)
    graph.tag = tag
    graph.call(key, graph.p.kernels[call[1]], *args)


class DetectionSplit:
    """Construct the recurrent suffix once. Every cross-lane read follows a joined pair."""

    def __init__(self, det, mask, *, cut=448, first=4, first_shared=None):
        # Legacy first counts complete local samplers. Explicit boundaries
        # are one-based and include the named operation on both lanes.
        if first_shared is None:
            first_shared = {4: (5, "sample"), 5: (6, "temporal")}.get(first)
        slots = det.p.exports.get("det.slots")
        cuts = (256, 288, 320) if slots else (448, 512)
        if cut not in cuts or first_shared not in ((4, "sample"), (5, "temporal"), (5, "sample"), (6, "temporal")):
            raise ValueError("Invalid detection cut")
        layer, op = first_shared
        self.first_shared = first_shared
        self.mask = mask
        self.cut = cut
        self.early = layer < 6
        self.pairs = []
        self._next(det.p)
        # Immediately before the cache there are four calls per later layer.
        stop = next(i for i, (tag, _, _) in enumerate(det.calls) if tag == ("det.restore" if slots else "det.cache"))
        start = stop - 4 * (7 - layer) + (2 if op == "sample" else 0)
        a, b, _ = det.ends
        tail = det.calls[start:stop]
        attention_fn = selected_queries if slots else detection_attention
        expected = [attention_fn, attention_fn, cached_byte_sampler, fused_update] * (7 - layer)
        if start < b or [key[0] for _, key, _ in tail] != expected[-len(tail) :]:
            raise ValueError("Unexpected detection tail")
        self.pairs[0][0].calls.extend(det.calls[b:start])
        temporal, _, _, final = tail[-4:]
        # The temporal features belong to domain 3. Never read
        # that cached region from domain 4. Keep an independent private copy.
        old = temporal[2][3]
        if old.pool != "old" or old.rows not in (600, 384) or old.size != old.rows * 1024 or old.rows != temporal[1][1]:
            raise ValueError("Expected recurrent feature keys")
        # The prep join orders these copies. The next detection packet
        # writes the opposite half while the map lane receives the keys.
        self.key_bytes = old.size
        self.send_keys, self.load_keys = Schedule(det.p), Schedule(det.p)
        args = (Tensor(1, PACKETS // 2 * CHUNK, "B", "split0"), mask, 0, old.size, 0, 0)
        self.send_keys.call((_relay_half, True), 1, old, *args)
        self.load_keys.call((_relay_half, False), 0, replace(old, pool="peer_keys", offset=0), *args)
        if slots:
            self._send(0, slots)
        if op == "sample":
            sample, update = tail[:2]
            for arg in (1, 2, 9):
                self._suffix(0, sample[2][arg])
            self._step(det.p, sample, update)
            self._exchange(update[2][22])
            tail = tail[2:]
        else:
            self._suffix(0, tail[0][2][1])
            self._send(0, tail[0][2][2])
            self._suffix(0, tail[2][2][9])
        for offset in range(0, len(tail), 4):
            temporal, attention, sample, update = tail[offset : offset + 4]
            self._step(det.p, temporal)
            self._exchange(temporal[2][0])
            self._step(det.p, attention, sample, update)
            # Temporal keys use a prefix of the current positions. The next
            # self-attention needs both stripes, so exchange them here.
            if update is not final:
                self._exchange(update[2][22])
        # Both motion lanes use the final features, positions, boxes and
        # logits. Exchange only the missing rows at this join.
        for arg in (0, 11, 12, 22):
            self._exchange(final[2][arg])
        if slots:
            # The scatter reads both quality stripes, including on lane 1.
            self._exchange(final[2][13])
        else:
            self._suffix(1, final[2][13])
        self._step(det.p)
        tail = self.pairs[-1][0]
        if slots:
            # Final stripes have been exchanged. Preserve the slots until
            # both lanes have rebuilt the row addresses used by motion.
            for side in self.pairs[-1]:
                side.calls.append(det.calls[stop])
            stop += 1
        cache = det.calls[stop:]
        if [args[6] for _, _, args in cache[:-1]] != [4, 6, 6, 7, 6]:
            raise ValueError("Unexpected detection cache order")
        keep, scores, old_scores, pose = cache[0][2][:4]
        ids = cache[3][2][0]
        tail.tag = "det.cache"
        if slots:
            quality = det.calls[stop - 1][2][3]
            tail.call((_selected_order,), 0, keep, ids, det.p.exports["rank"], mask, scores, quality, old_scores, pose, slots)
        else:
            tail.call((_order,), 0, keep, ids, det.p.exports["rank"], mask, scores, final[2][13], old_scores, pose)
        tail.calls.extend(cache[1:3] + cache[4:])
        self.prefix = a, b

    def _next(self, p):
        self.pairs.append((Schedule(p), Schedule(p)))
        self.used = [0, 0]
        self.receives = [[], []]

    def _send(self, lane, source):
        # One DMA-only packet per sender. Alternate halves so a new
        # send never races a previous receive in the same pair.
        half = PACKETS // 2 * CHUNK
        packet = Tensor(1, half, "B", f"split{lane}", offset=(len(self.pairs) % 2) * half)
        base = self.used[lane]
        size = align(source.size)
        self.used[lane] += (size + CHUNK - 1) // CHUNK
        if self.used[lane] > PACKETS // 2:
            raise ValueError("Detection packet overflow")
        args = (packet, self.mask, base, size, 0, lane)
        self.pairs[-1][lane].call((_relay_half, True), 1, source, *args)
        self.receives[1 - lane].append((source, *args))

    def _suffix(self, lane, x):
        self._send(lane, _slice(x, self.cut, x.rows - self.cut))

    def _exchange(self, x):
        self._send(0, _slice(x, 0, self.cut))
        self._suffix(1, x)

    def _step(self, p, *calls):
        receives = self.receives
        self._next(p)
        for lane, graph in enumerate(self.pairs[-1]):
            for args in receives[lane]:
                graph.call((_relay_half, False), 0, *args)
            for op in calls:
                _stripe(graph, op, lane, self.cut)

    def bind(self, ex):
        allocate = ex.session.buffer
        ex.buffers.update(
            peer_keys=allocate(self.key_bytes, processes=[1]),
            split0=allocate(PACKETS * CHUNK, dma_only=True),
            split1=allocate(PACKETS * CHUNK, dma_only=True),
        )

    def rounds(self, heads):
        det, peer = heads.prep.rounds[1]
        a, b = self.prefix
        left = heads.calls(det, 0)
        first, last = heads.tripled_rounds("map")
        # Finish refinement before reusing the map workspace for detection.
        # Only persistent outputs feed the cache. Defer it and ego preparation
        # until the other lane ranks objects, just before the motion exchange.
        calls = heads.graph("map").calls
        if (
            len(last) < 5
            or calls[-5][1] not in ((fused_update, 100, 2), (fused_update, 64, 2))
            or any(tag != "map.cache" for tag, _, _ in calls[-4:])
        ):
            raise ValueError("Expected final map refinement and cache")
        advance = 0
        if self.early:
            # Use the slack at the prep join to finish the first map sampler.
            advance = 1 + next(i for i, (_, key, _) in enumerate(calls) if key[0] == cached_byte_sampler)
        yield left[:a] + heads.calls(self.send_keys, 0), heads.calls(peer, 1) + first[:advance], True
        # Neither lane needs a peer result until the first stripe exchange.
        # Keep both continuations in one independent list per lane.
        det_body = left[a:b]
        map_body = heads.calls(self.load_keys, 1) + first[advance:] + last[:-4]
        for i, (main, remote) in enumerate(self.pairs):
            left = heads.calls(main, 0)
            right = heads.calls(remote, 1)
            if i == 0:
                left = det_body + left
                right = map_body + right
            if i == len(self.pairs) - 1:
                right = last[-4:] + heads.calls(heads.pre_motion[1], 1) + right
                left.extend(heads.transfers.exchange(0, send=True, joint=False, split=True))
                right.extend(heads.transfers.exchange(1, send=True, joint=False))
            yield left, right, True
