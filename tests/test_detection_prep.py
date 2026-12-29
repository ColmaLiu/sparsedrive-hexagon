"""The dual projection schedule shares only the two explicit DMA packets."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sparsedrive.device import Heads
from sparsedrive.detection_prep import ANCHORS, PACKET, DetectionPrep, _relay
from sparsedrive.geometry import embed_rows
from sparsedrive.dense import anchor_embedding
from sparsedrive.projection import rows_kernel
from sparsedrive.resident import Schedule, Tensor


def _graph(p, warm):
    g = Schedule(p)
    feature = Tensor(900, 256)
    if warm:
        g.tag = "det.initial"
        warp = Tensor(600, 11)
        pos = Tensor(600, 256)
        g.call((rows_kernel,), 0, warp, p.state["det.anchor"][0])
        g.call((anchor_embedding,), 0, pos, warp)
    for i in range(6):
        if i:
            g.split()
            g.call(("temporal",), 0, feature, pos if warm else feature)
            g.call(("self",), 0, feature)
        g.tag = "deform"
        camera = Tensor(6, 256)
        g.call((embed_rows, 16), 0, camera, p.camera, i)
        g.call(("sample",), 0, i, camera)
        g.call(("update",), 0, i)
        if i == 0 and warm:
            g.call(("insert",), 0, feature, warp, pos)
    g.split()
    return g


@pytest.mark.parametrize("warm", [False, True])
def test_dual_preparation(warm):
    p = SimpleNamespace(
        kernels={},
        camera=Tensor(6, 16, pool="input"),
        state={"det.anchor": tuple(Tensor(600, 11, pool=pool, offset=614400) for pool in ("old", "new"))},
    )
    graphs = [_graph(p, False), _graph(p, True)]
    original = graphs[int(warm)].calls[:]
    h = Heads.__new__(Heads)
    h.prev = warm
    h.prep = DetectionPrep(graphs)
    det, peer = h.prep.rounds[int(warm)]
    assert graphs[int(warm)].calls == original
    a, b, last = det.ends
    assert det.calls[:a] == original[2 if warm else 0 : (2 if warm else 0) + 3]
    assert det.calls[a][1] == (_relay, False, PACKET)
    assert peer.calls[-1][1] == (_relay, True, PACKET)
    assert det.calls[a][2][1].pool == peer.calls[-1][2][0].pool == "prep_packet"
    assert det.calls[b][1] == ("sample",) and det.calls[b][2][0] == 3
    assert det.calls[last - 1][1] == (_relay, True, ANCHORS)
    assert det.calls[-1][2][1].offset == 614400
    if warm:
        assert peer.calls[0][1] == (_relay, False, ANCHORS)
        assert peer.calls[1][2][1].pool == "prior_anchors"
        assert peer.calls[2][2][1] is peer.calls[1][2][0]
        assert det.calls[a + 1][1] == ("insert",)
        for x, op in zip(det.calls[a + 1][2][1:], peer.calls[1:3], strict=True):
            assert x.pool == "local_prep" and x.offset == op[2][0].offset
    sends = [args for _, key, args in peer.calls if key == (embed_rows, 16)]
    uses = [args for _, key, args in det.calls if key == ("sample",)]
    assert len(sends) == 5 and len(uses) == 6
    for i, (out, src, w) in enumerate(sends, 1):
        layer, cam = uses[i]
        assert w == layer == i and src is p.camera
        assert cam.pool == "local_prep" and out.pool == "prepared"
        assert cam.offset == out.offset == (i - 1) * 6 * 256 * 4
    h.calls = lambda graph, lane: graph.calls
    h.groups = lambda _: iter([[i] for i in range(6)])
    x, y, z = h.dual_rounds()
    assert x == (det.calls[:a], peer.calls, True)
    assert y == (det.calls[a:b], [0, 1, 2], False) and z == (det.calls[b:], [3, 4, 5], True)

    h.dual = True
    h.ex = Mock(buffers={})
    h.ex.session.buffer.side_effect = lambda n, processes=None: SimpleNamespace(size=n, lanes=processes)
    h.prep.bind(h.ex)
    buffers = h.ex.buffers
    assert buffers["local_prep"].lanes == [0] and buffers["prepared"].lanes == [1]
    assert buffers["prior_anchors"].lanes == [1]
    assert buffers["prep_packet"].size == PACKET and buffers["prep_packet"].lanes is None
    old, new = buffers["anchor_in"], buffers["anchor_out"]
    h.reset()
    h.rollback()
    assert buffers["anchor_in"] is old
    h.commit()
    assert buffers["anchor_in"] is new and buffers["anchor_out"] is old
    h.commit()
    assert buffers["anchor_in"] is old and buffers["anchor_out"] is new


def test_local_projections_precede_the_preparation_join():
    p = SimpleNamespace(
        kernels={},
        camera=Tensor(6, 16, pool="input"),
        state={"det.anchor": tuple(Tensor(600, 11, pool=pool, offset=614400) for pool in ("old", "new"))},
    )
    prep = DetectionPrep([_graph(p, False), _graph(p, True)], split=True)
    det, peer = prep.rounds[1]
    a, b, _ = det.ends
    row = 6 * 256 * 4
    assert [args[0].offset for _, key, args in det.calls[:a] if key == (embed_rows, 16) and args[0].pool == "local_prep"] == [
        0,
        row,
        2 * row,
    ]
    assert [args[0].offset for _, key, args in peer.calls if key == (embed_rows, 16)] == [3 * row, 4 * row]
    for send, (_, key, args) in enumerate((det.calls[a], peer.calls[-1])):
        assert key == (_relay, bool(send), PACKET - 3 * row)
        assert args[send].offset == 3 * row and args[1 - send].offset == 0
    assert det.calls[b][1] == ("sample",)
