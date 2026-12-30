"""Check query cuts, key visibility and lifetime of the DMA packets."""

from types import SimpleNamespace

import pytest
from tilelang.hexagon.runtime.session import Session

from sparsedrive.attention_fused import detection_attention, detection_queries, selected_queries
from sparsedrive.detection_rows import restore_objects
from sparsedrive.detection_split import DetectionSplit, _relay_half, _order, check_packets
from sparsedrive.device import Heads
from sparsedrive.perception import Layers
from sparsedrive.refinement import fused_update
from sparsedrive.resident import Tensor, align
from sparsedrive.sampler import cached_byte_sampler
from sparsedrive.transfers import CHUNK, PACKETS, relay


def _tail(layers=2, history_keys=600, rows=900):
    g = Layers(SimpleNamespace(kernels={}, exports={"rank": Tensor(300, 5, pool="outputs")}))
    g.ends = [0, 0, 7]
    feat = Tensor(history_keys, 256, pool="old")
    cam = Tensor(6, 256, pool="local_prep", offset=24576)
    slots = None
    if rows == 600:
        slots = g.p.exports["det.slots"] = Tensor(900, 2, pool="outputs")
    attention = selected_queries if slots else detection_attention
    stripe = (rows,) if slots else ()
    x, pos, anchor = Tensor(rows, 256), Tensor(rows, 256), Tensor(rows, 11)
    for i in range(layers):
        final = i + 1 == layers
        if i:
            tmp = Tensor(rows, 256)
            g.call((attention, history_keys, False, *stripe), 0, tmp, x, pos, feat, pos)
            x = Tensor(rows, 256)
            g.call((attention, rows, True, *stripe), 0, x, tmp, pos, tmp, pos)
        y = Tensor(rows, 256)
        g.call((cached_byte_sampler, rows, True), 4, 0, x, pos, 0, y, 0, 0, 0, cam, anchor)
        pool = "outputs" if final and not slots else "work"
        z, a, p, cls, quality = [Tensor(rows, cols, pool=pool) for cols in (256, 11, 256, 10, 2)]
        g.call((fused_update, rows, 3 if final else 1), 0, z, y, x, *([0] * 8), a, cls, quality, pos, anchor, *([0] * 6), p)
        x, pos, anchor = z, p, a
    if slots:
        packed = x, anchor, cls, quality, pos
        x, anchor, cls, quality, pos = (Tensor(900, t.cols, pool="outputs") for t in packed)
        g.tag = "det.restore"
        g.call((restore_objects,), 0, x, anchor, cls, quality, pos, *packed, slots)
    g.tag = "det.cache"
    old = Tensor(1, 1201, pool="old")
    pose = Tensor(1, 32, pool="input")
    keep = g.row("Select", Tensor(1, 1500), cls, old, pose, n=10, k=600, rows=900, start=1)
    for src in (x, anchor):
        g.row("Keep", Tensor(600, src.cols, pool="new"), src, src, keep)
    ids = g.row("Ids", Tensor(1, 901, "i", "outputs"), old, pose, rows=900, k=600)
    g.row("Keep", Tensor(1, 1201, pool="new"), ids, cls, keep, n=0, k=600, rows=600, count=600)
    g.call(("anchors",), 0, anchor)
    return g


@pytest.mark.parametrize("cut", [448, 512])
@pytest.mark.parametrize("first", [4, 5])
@pytest.mark.parametrize("history_keys", [384, 600])
def test_both_query_stripes(cut, first, history_keys):
    det = _tail(history_keys=history_keys)
    split = DetectionSplit(det, Tensor(1, 928, "i", "outputs"), cut=cut, first=first)
    send = split.send_keys.calls[0][2]
    receive = split.load_keys.calls[0][2]
    assert send[1:] == receive[1:] and send[3:5] == (0, history_keys * 1024)
    ex = SimpleNamespace(session=SimpleNamespace(buffer=lambda size, **kw: (size, kw)), buffers={})
    split.bind(ex)
    assert ex.buffers["peer_keys"] == (history_keys * 1024, {"processes": [1]})
    assert det.calls[-6][2][9] == 600
    assert send[0].pool == "old" and receive[0].pool == "peer_keys"
    assert len(split.pairs) == (5 if first == 4 else 4)
    tail = split.pairs[-1][0].calls
    assert tail[-4:] == det.calls[-5:-3] + det.calls[-2:]
    select, ids = det.calls[-6][2], det.calls[-3][2]
    assert tail[-5][1:] == (
        (_order,),
        (select[0], ids[0], det.p.exports["rank"], split.mask, select[1], det.calls[-7][2][13], *select[2:4]),
    )
    for lane in (0, 1):
        calls = [op for pair in split.pairs for op in pair[lane].calls]
        (temp, attn) = [args for _, key, args in calls if key[0] is detection_queries]
        for args, keys in ((temp, history_keys), (attn, 900)):
            for x in args[:3]:
                assert (x.rows, x.offset) == ((900 - cut, cut * 1024) if lane else (cut, 0))
            assert args[3].rows == keys and args[4].rows == 900
            assert args[3].offset == args[4].offset == 0
        assert temp[3].pool == ("peer_keys" if lane else "old")
        ((_, _, args),) = [op for op in calls if op[1][0] == fused_update and op[1][2] == 3]
        for index in (0, 11, 12, 13, 22):
            x = args[index]
            assert x.pool == "outputs" and x.offset % 128 == 0
            assert x.offset + x.size == (900 if lane else cut) * x.cols * 4

    for step, (before, after) in enumerate(zip(split.pairs, split.pairs[1:])):
        for lane in (0, 1):
            sends = [args for _, key, args in before[lane].calls if key == (_relay_half, True)]
            receives = [args for _, key, args in after[1 - lane].calls if key == (_relay_half, False)]
            start = ((step + 1) % 2) * (PACKETS // 2)
            cursor = 0
            for src, dst in zip(sends, receives, strict=True):
                assert src[1:] == dst[1:] and src[1].pool == f"split{lane}"
                assert src[1].offset == start * CHUNK
                assert src[3] == cursor and src[4] == align(src[0].size) == align(dst[0].size)
                assert src[0].offset == dst[0].offset
                cursor += (src[4] + CHUNK - 1) // CHUNK
            assert cursor <= PACKETS // 2
            if step == len(split.pairs) - 2:
                assert len(sends) == (5 if lane else 4)
                assert all(arg[0].rows == (900 - cut if lane else cut) for arg in sends)


@pytest.mark.parametrize("cut", [448, 512])
@pytest.mark.parametrize(
    "boundary, calls",
    [
        ((4, "sample"), [2, 1, 3, 1, 3]),
        ((5, "temporal"), [1, 3, 1, 3]),
        ((5, "sample"), [2, 1, 3]),
        ((6, "temporal"), [1, 3]),
    ],
)
def test_shared_start(cut, boundary, calls):
    det = _tail(layers=3)
    split = DetectionSplit(det, Tensor(1, 928, "i", "outputs"), cut=cut, first_shared=boundary)
    for side in (0, 1):
        stripes = [[(key[0], args) for _, key, args in pair[side].calls if key[0] != _relay_half] for pair in split.pairs[1:-1]]
        assert list(map(len, stripes)) == calls
        assert stripes[0][0][0] == (detection_queries if boundary[1] == "temporal" else cached_byte_sampler)
        for group in stripes:
            for fn, args in group:
                assert args[1].rows == (900 - cut if side else cut)
                if fn == cached_byte_sampler:
                    assert args[8].pool == ("prepared" if side else "local_prep")


@pytest.mark.parametrize("rows", [100, 64])
def test_frame_call_boundaries(rows):
    # Use the production split and list builders. Only the device bindings
    # are stubs, so changes to the number of pairs affect the test.
    det = _tail()
    heads = Heads.__new__(Heads)
    heads.dual = True
    heads.ex = SimpleNamespace(session=Session)
    heads.split = DetectionSplit(det, Tensor(1, 928, "i", "outputs"))
    heads.prep = SimpleNamespace(rounds=[(det, det)] * 2)
    heads.encoder = SimpleNamespace(stages=lambda i: [("camera", (i, i + 3))])
    heads.transfers = SimpleNamespace(ingress=int, exchange=lambda lane, **kw: [lane], restore=int, egress=int)
    heads.joint_parts = [det, det]
    heads.pre_motion = [det, SimpleNamespace(calls=[("ego", (), ())])]
    lines = det.calls[:6] + [("update", (fused_update, rows, 2), ())] + [("map.cache", (), ())] * 4
    heads.graphs = {"map": [SimpleNamespace(calls=lines, ends=[1, 2, 3, 4, 5, len(lines)])], "decoded": [det]}
    heads.calls = lambda graph, lane: [tag for tag, _, _ in graph.calls]

    heads.prev = None
    cold = [pair for _, pair in heads.items()]
    assert len(cold) == 6 and all(pair.group is None for pair in cold)
    heads.prev = (1.0, None)
    labels, pairs = zip(*heads.items())
    assert labels == ("image",) + ("perception",) * 6 + ("joint", "decoded")
    assert all(p.join for p in pairs)
    assert pairs[2].right[-1] == "update"
    delayed = ["map.cache"] * 4 + ["ego"]
    assert all(tag not in pairs[2].right for tag in delayed)
    assert pairs[6].right[:5] == delayed
    lines.pop()
    with pytest.raises(ValueError, match="final map refinement"):
        list(heads.items())
    assert {i: p.group for i, p in enumerate(pairs) if p.group} == {
        0: Session.ListGroup(2, 16, 12),
        3: Session.ListGroup(6, 16, 12),
    }


def test_invalid_stripe():
    with pytest.raises(ValueError):
        DetectionSplit(_tail(), None, first_shared=(3, "sample"))
    with pytest.raises(ValueError):
        DetectionSplit(_tail(), None, cut=450)
    with pytest.raises(ValueError):
        detection_attention(900, True, 4, rows=451)
    with pytest.raises(ValueError):
        cached_byte_sampler(448, False, 4)
    with pytest.raises(ValueError):
        fused_update(448, 1, 6)


def test_bound_packets():
    kernels = {(fn, send): object() for fn in (relay, _relay_half) for send in (True, False)}
    local = SimpleNamespace(nbytes=512)

    def move(send, offset):
        packet = SimpleNamespace(id=9, offset=offset, nbytes=CHUNK, dma_only=True)
        return kernels[_relay_half, send], int(not send), (local, packet, None, 0, 512, 0, 0)

    def item(*ops, join=True):
        return SimpleNamespace(left=[o for o in ops if not o[1]], right=[o for o in ops if o[1]], join=join)

    first = item(move(True, 0))
    middle = item(move(False, 0), move(True, CHUNK))
    last = item(move(False, CHUNK))
    check_packets(kernels, [first, middle, last])
    with pytest.raises(ValueError, match="Overwriting"):
        check_packets(kernels, [first, item(move(False, 0), join=False), first])
    with pytest.raises(ValueError, match="Unconsumed"):
        check_packets(kernels, [first, item()])
    with pytest.raises(ValueError, match="Missing"):
        check_packets(kernels, [first, last])


@pytest.mark.parametrize("cut", [256, 288, 320])
@pytest.mark.parametrize("boundary", [(4, "sample"), (5, "temporal"), (5, "sample"), (6, "temporal")])
def test_selected_detection_split(cut, boundary):
    det = _tail(3, 384, 600)
    mask = Tensor(1, 928, "i", "outputs")
    split = DetectionSplit(det, mask, cut=cut, first_shared=boundary)
    slots = det.p.exports["det.slots"]
    assert split.key_bytes == 384 * 1024
    for lane, count in enumerate((cut, 600 - cut)):
        calls = [op for pair in split.pairs for op in pair[lane].calls]
        transfer = [args for _, key, args in calls if key == (_relay_half, lane == 0) and args[0] is slots]
        assert len(transfer) == 1 and transfer[0][4] == align(slots.size)
        attention = [(key, args) for _, key, args in calls if key[0] is selected_queries and key[-1] == count]
        assert len(attention) >= 2
        for (_, keys, norm, rows), args in attention:
            assert rows == args[0].rows == args[1].rows == args[2].rows == count
            assert args[3].rows == keys == (600 if norm else 384)
            assert args[4].rows == 600
        restore = [args for _, key, args in split.pairs[-1][lane].calls if key == (restore_objects,)]
        assert len(restore) == 1 and restore[0][-1] is slots
        assert all(x.rows == 900 for x in restore[0][:5])
        assert all(x.rows == 600 for x in restore[0][5:10])
    assert split.pairs[-1][0].calls[-5][2][-1] is slots
    with pytest.raises(ValueError, match="cut"):
        DetectionSplit(det, mask, cut=448)
