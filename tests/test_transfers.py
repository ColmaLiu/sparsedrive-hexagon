"""The two motion slices cover complete lines in both history generations."""

from types import SimpleNamespace

import pytest

from sparsedrive.resident import Program, Tensor
from sparsedrive.transfers import CHUNK, PACKETS, Transfers, decoded_out, relay
from tilelang.hexagon.runtime.session import lower_kernels


def test_compiled_packet_roles():
    for send in (False, True):
        ((_, src, _, _),) = lower_kernels([(relay(send, 4), [int(send)])])
        assert src.dma_only_indices == {1}
        assert "tl_hexagon_dma_async_submit(" in src
        assert "tl_hvx_vec_" in src or "uint8_t128*" in src


@pytest.mark.parametrize("objects,split", [(900, 144), (900, 448), (900, 752), (600, 144), (600, 304), (600, 448)])
def test_motion_packets(objects, split):
    p = Program(dict(modules={}, frame_graph={}), 4)
    p.exports["det.instance_feature"] = Tensor(objects, 256)
    bank = 4 * (objects + 1)
    for key, shape in (("tracks", (objects + 1, 4)), ("features", (bank, 256)), ("boxes", (bank, 11))):
        p.history(key, *shape)
    for i, n, width in ((0, 6 * objects, 24), (1, 18, 12)):
        p.exports[f"joint.{i}.classification.0"] = p.reserve(n, 1, "outputs")
        p.exports[f"joint.{i}.prediction.0"] = p.reserve(n, width, "outputs")
    mask = p.reserve(1, 928, "outputs", "i")
    io = Transfers(p, mask, {"rank": Tensor(1, 32), "lines": Tensor(1, 42, offset=247552), "chosen": Tensor(1, 30, offset=265344)})
    buffers = {k: SimpleNamespace(at=lambda start, size: (start, size)) for k in p.sizes}
    io.ex = SimpleNamespace(p=p, kernels={(relay, d): d for d in (False, True)}, buffers=buffers)
    io.private = buffers.copy()
    io.packets = {(i, True): object() for i in range(2)}

    received = []
    for lane in range(2):
        sent = list(io.exchange(lane, send=True, joint=True))
        got = list(io.exchange(1 - lane, send=False, joint=True))
        assert [args for _, _, args in sent] == [args for _, _, args in got]
        cursor = 0
        intervals = []
        for _, process, (buf, wire, _, start, n, stride, side) in sent:
            assert buf[1] == n and start == cursor and side == lane == process
            assert wire is io.packets[lane, True]
            cut = split * stride
            a, b = (cut, n) if side else (0, cut)
            assert 0 <= a < b <= n and a % 128 == b % 128 == 0
            cursor += (n + CHUNK - 1) // CHUNK
            intervals.append((a, b, n))
        assert cursor <= PACKETS
        received.append(intervals)
    left, right = received
    assert (len(left), len(right)) == (4, 6)
    for (a, b, n), (c, d, total) in zip(left, right[:4], strict=True):
        assert a == 0 and b == c and d == n == total
    assert right[4] == (0, 1024, 1024)
    # The post-attention ego row supersedes the initial ego feature.
    ego, end, stride = list(io.ranges(1, True))[-2]
    features = p.state["features"][1]
    assert end is ego and stride == 0 and ego.pool == features.pool
    assert ego.size == 1024 and ego.offset + ego.size == features.offset + features.size
    assert io.spans == ((0, 247552), (247552, 17920))
    io.advance()
    assert io.private["old"] is buffers["new"] and io.private["new"] is buffers["old"]


def test_decode_delivery():
    p = Program(dict(modules={}, frame_graph={}), 4)
    p.exports["det.instance_feature"] = Tensor(900, 256)
    outputs = {"rank": Tensor(1, 32, offset=128), "lines": Tensor(1, 42, offset=384), "chosen": Tensor(1, 30, offset=768)}
    io = Transfers(p, None, outputs)

    def buffer(lane):
        return SimpleNamespace(at=lambda start, size: (lane, start, size))

    io.ex = SimpleNamespace(kernels={(decoded_out, size): size for _, size in io.spans}, buffers={"outputs": buffer(0)})
    io.private = {"outputs": buffer(1)}
    io.readback = buffer(2)
    assert io.egress(0) == (256, 0, ((0, 128, 256), (2, 0, 256)))
    assert io.egress(1) == (512, 1, ((1, 384, 512), (2, 256, 512)))
    for offset in (128, 256, 896):
        with pytest.raises(ValueError, match="I/O layout"):
            Transfers(p, None, {**outputs, "lines": Tensor(1, 42, offset=offset)})


def test_split_handoff():
    p = Program(dict(modules={}, frame_graph={}), 4)
    p.exports["det.instance_feature"] = Tensor(900, 256)
    outputs = {"rank": Tensor(1, 32, offset=128), "lines": Tensor(1, 42, offset=384), "chosen": Tensor(1, 30, offset=768)}
    ids = p.exports["det.instance_id"] = p.reserve(1, 901, "outputs", "i")
    mask = p.reserve(1, 928, "outputs", "i")
    io = Transfers(p, mask, outputs)
    io.ex = SimpleNamespace(p=p)
    assert list(io.ranges(0, False, split=True)) == [(ids, ids, 0), (mask, mask, 0)]
