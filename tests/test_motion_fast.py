"""On-chip attention, trajectories, and persistent state of the fused planner."""

from pathlib import Path
import os

import numpy as np
import pytest

from sparsedrive.device import Heads
from sparsedrive.common import attention_math, masked_softmax, q10_attention
from sparsedrive.motion import selected_ffn
from sparsedrive.motion_attention import map_block, small_attention, selected_attention
from sparsedrive.motion_ego import ego_kernel, ego_weights
from sparsedrive.motion_history import (
    selected_slots,
    selected_history,
    short_attention,
    update_queue,
    encode_past,
    prepare_slots,
    attend_history,
)
from sparsedrive.motion_modes import predict_modes, wave
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.env import current_environment
from tilelang.hexagon.intrinsics.crouton import make_hmx_output_layout
from tilelang.hexagon.runtime.session import Session, lower_kernels


def test_ego_tiles():
    x = np.random.default_rng(35).normal(size=(256, 256, 9)).astype("e")
    packed = ego_weights(x)
    pixels = packed.reshape(8, 72, 16, 32, 2).transpose(0, 3, 1, 2, 4).reshape(256, 9, 256)
    np.testing.assert_array_equal(pixels, x.transpose(0, 2, 1))


def test_selected_exponentials():
    ops = [selected_history(4), selected_attention(True, 4), selected_attention(False, 4)]
    enabled = current_environment().get("HEXAGON_DSP_ARCH") == "v73"
    kernels = lower_kernels([(op, [0]) for op in [*ops, selected_ffn(4)]])
    for _, src, *_ in kernels[:-1]:
        assert ("tl_hvx_exp2_q10(" in src) == enabled
    # Fast rsqrt in map attention must stop at the feed-forward boundary.
    assert ("tl_hvx_rsqrt_fast(" in kernels[2][1]) == enabled
    assert kernels[-1][1].count("tl_hvx_rsqrt(") == 2


def test_exact_attention_scope():
    from sparsedrive.attention_fused import detection_attention
    from sparsedrive.line_attention import line_attention
    from sparsedrive.sampler import cached_byte_sampler

    enabled = current_environment().get("HEXAGON_DSP_ARCH") == "v73"
    with attention_math(exact=True):
        with attention_math(exact=False):
            assert q10_attention(4) == enabled
        assert not q10_attention(4)
        ops = [detection_attention(900, True, 4), line_attention(True, 4), cached_byte_sampler(100, True, 4)]
        ops += [selected_history(4), selected_attention(True, 4)]
    assert q10_attention(4) == enabled
    for _, src, *_ in lower_kernels([(op, [0]) for op in ops]):
        assert "tl_hvx_exp2_q10(" not in src


def test_compact_source():
    ops = [update_queue(4), encode_past(32, 4), prepare_slots(4), attend_history(4)]
    queue, encode, slots, attend = [x[1] for x in lower_kernels([(op, [0]) for op in ops])]
    for src in (queue, encode, slots, attend):
        assert "TL_HEXAGON_IMPORTED_SOURCE" not in src and "tl_grid_sync" in src
    assert "while (" in queue
    assert "tl_hvx_rsqrt" in encode
    assert slots.count("tl_hexagon_hmx_gemm<") == 1
    assert "tl_hvx_exp2_q10(" not in attend
    assert "tl_hvx_reduce_rows" in attend and "tl_hexagon_dma_" in attend


def test_motion_source():
    ops = [ego_kernel(4), small_attention(True, 4), small_attention(False, 4), predict_modes(4)]
    ego, obj, lanes, modes = [x[1] for x in lower_kernels([(op, [0]) for op in ops])]
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in ego and ego.count("tl_hexagon_hmx_gemm<") == 2
    assert "tl_crouton_copy<" in ego and "tl_grid_sync" in ego
    for src, products in [(obj, 8), (lanes, 6)]:
        assert "tl_hvx_exp2_q10(" not in src
        assert "TL_HEXAGON_IMPORTED_SOURCE" not in src and "tl_grid_sync" in src
        assert src.count("tl_hexagon_hmx_gemm<") == products
        assert "tl_hvx_reduce_rows<TL_REDUCE_MAX" in src and "tl_hvx_reduce_rows<TL_REDUCE_SUM" in src
        assert "tl_crouton_copy<" in src and "tl_hvx_rsqrt" in src
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in modes and "tl_hvx_rsqrt" in modes
    assert modes.count("tl_hexagon_hmx_gemm<") == 4


def test_map_block_source():
    src = lower_kernels([(map_block(4), [0])])[0][1]
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in src and src.count("tl_parallel_for") == 1
    assert "tl_hvx_rsqrt_fast(" not in src and "tl_hvx_exp2_q10(" not in src
    assert src.count("tl_grid_sync(") == 1
    assert src.count("tl_hexagon_hmx_gemm<") == 9
    assert "tl_hvx_reduce_rows<TL_REDUCE_MAX" in src and "tl_hvx_rsqrt" in src


def test_selected_slots_source():
    src = lower_kernels([(selected_slots(4), [0])])[0][1]
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in src and src.count("tl_parallel_for") == 1
    assert src.count("tl_grid_sync(") == 2
    assert src.count("tl_hexagon_hmx_gemm<") == 5
    assert "tl_hvx_rsqrt" in src


def score_tile(width, valid):
    @T.prim_func
    def softmax(y: T.Tensor((32, width), "float16"), x: T.Tensor((32, width), "float16")):
        with T.Kernel(1):
            scores = T.alloc_shared((32, width), "float16")
            T.annotate_layout({scores: make_hmx_output_layout(scores)})
            T.copy(x, scores)
            masked_softmax(scores, None, None, 32, width, width, 32, valid)
            T.copy(scores, y)

    return softmax


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_motion_softmax_device():
    sizes = [(32, 10), (64, 51)]
    rng = np.random.default_rng(34)
    with Session([(score_tile(d, n), [0]) for d, n in sizes]) as s:
        for kernel, (d, n) in zip(s.kernels, sizes, strict=True):
            x = (rng.normal(size=(32, d)) * d**0.5).astype("e")
            x[0, :n] = 0
            x[1, n - 1] = 1200
            x[:, n:] = 60000
            src, dst = s.buffer(x.nbytes), s.buffer(x.nbytes)
            src.write(x)
            dst.write(np.full_like(x, np.nan))
            kernel(dst, src)
            y = np.frombuffer(dst.read(), "e").reshape(x.shape)
            z = x[:, :n].astype("d") * d**-0.5
            exp = np.exp(z - z.max(axis=1, keepdims=True))
            np.testing.assert_allclose(y[:, :n], exp / exp.sum(axis=1, keepdims=True), atol=2e-6, rtol=0.001)
            np.testing.assert_array_equal(y[:, n:], 0)


def check_history(b, g, frame):
    p = b.program

    def read(name):
        return b.ex.read(p.state[name][1])

    def ref(key):
        return g["after.queue." + key].reshape(-1)

    tracks = read("tracks")
    np.testing.assert_array_equal(tracks[:900, 0].view("i"), ref("prev_instance_id"))
    np.testing.assert_array_equal(tracks[:900, 2].view("i"), ref("period"))
    np.testing.assert_array_equal(tracks[900:, 2].view("i"), ref("ego_period"))
    np.testing.assert_allclose(tracks[:900, 1], ref("prev_confidence"), atol=1e-6)
    np.testing.assert_allclose(read("status").ravel(), ref("prev_ego_status"), atol=0.01, rtol=0.01)
    for key, field, n in [("boxes", "anchor_queue", 11), ("features", "instance_feature_queue", 256)]:
        data = read(key).reshape(901, 4, n)
        for i in range(frame + 1):
            slot = data[:, 3 - frame + i]
            np.testing.assert_allclose(slot[:900].ravel(), ref(f"{field}.{i}"), atol=1e-4, rtol=1e-4)
            ego = ref(f"ego_{field.removeprefix('instance_')}.{i}")
            if key == "features" and i == frame:
                assert np.linalg.norm(slot[900] - ego) < 0.01 * np.linalg.norm(ego)
            else:
                np.testing.assert_allclose(slot[900], ego, atol=1e-4, rtol=1e-4)


def check_full_queue(b):
    # Exercise the final padded group, first match and confidence cutoff.
    ex = b.ex
    graph = b.graphs["joint"][0]
    _, key, args = next(call for call in graph.calls if call[1][0] is update_queue)
    fn = ex.kernels[key]
    tracks, index = args[:2]
    ids, old = args[6:8]
    pose = args[-1]
    previous = np.zeros((901, 4), "f")
    previous[:, 0].view("i")[:] = np.arange(901)
    previous[:, 1] = 0.9
    previous[:, 2].view("i")[:] = 4
    data = np.zeros(32, "f")
    data[:16] = np.eye(4).ravel()
    data[18:20] = 1
    ex.bind(pose).write(data)
    ex.bind(old).write(previous)
    ex.bind(ids).write(np.arange(901, dtype="i"))
    fn(*map(ex.bind, args))
    order = ex.read(index).ravel()
    np.testing.assert_array_equal(order[:2], [2703, 901])
    np.testing.assert_array_equal(order[960:1862], np.arange(902) * 4)
    np.testing.assert_array_equal(order[1888 : 1888 + 3604], np.arange(3604))
    np.testing.assert_array_equal(ex.read(tracks)[:, 2].view("i"), 4)
    previous[:3, 0].view("i")[:] = -1
    previous[0, 1] = 0.2
    current = np.arange(901, dtype="i")
    current[:3] = [-1, 0, 2047]
    data[18] = 0
    ex.bind(pose).write(data)
    ex.bind(ids).write(current)
    ex.bind(old).write(previous)
    fn(*map(ex.bind, args))
    state = ex.read(tracks).view("i")
    np.testing.assert_array_equal(state[:3, 3], [1, -1, -1])
    np.testing.assert_array_equal(state[[0, 1, 2, 900], 2], [4, 1, 1, 1])


def short_kernel():
    @T.prim_func
    def short(q: T.Tensor((96, 512), "float32"), k: T.Tensor((384, 512), "float32"), v: T.Tensor((384, 512), "float32")):
        with T.Kernel(4, num_workers=4) as wk:
            for i in T.serial(24):
                r = i * 4 + wk
                short_attention(q, k, v, r, r * 4, 2 + r % 3)

    return short


def check_short(session):
    rng = np.random.default_rng(51)
    # Invalid keys and values must not contribute to any weighted sum.
    q = rng.normal(size=(96, 8, 64)).astype("f")
    k = rng.normal(size=(96, 4, 8, 64)).astype("f")
    v = rng.normal(size=k.shape).astype("f")
    ref = np.zeros_like(q)
    for r in range(len(q)):
        n = 2 + r % 3
        k[r, n:] = v[r, n:] = np.nan
        t = (k[r, :n] * q[r]).sum(-1) / 8
        e = np.exp(t - t.max(0))
        ref[r] = np.sum(v[r, :n] * (e / e.sum(0))[:, :, None], axis=0)
    args = []
    for x in (q, k, v):
        dev = session.buffer(x.nbytes)
        dev.write(x)
        args.append(dev)
    session.kernels[-2](*args)
    got = np.frombuffer(args[0].read(), "f").reshape(q.shape)
    np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_short_device():
    with Session([(short_kernel(), [0]), (angle_kernel(), [0])]) as s:
        check_short(s)
        check_angles(s)


def angle_kernel():
    @T.prim_func
    def angles(out: T.Tensor((1536, 128), "float32"), positions: T.Tensor((1536,), "float32"), inv: T.Tensor((64,), "float32")):
        with T.Kernel(4, num_workers=4) as wk:
            for i in T.serial(384):
                r = i * 4 + wk
                wave(out, r, 0, inv, positions[r])

    return angles


def check_angles(session):
    # Check the production helper before rounding each pair into a half tile.
    wave = np.logspace(0, 4, 64, dtype="f")
    positions = np.linspace(-55, 55, 1536, dtype="f") * np.float32(2 * np.pi)
    angles = positions[:, None] / wave
    expected = np.stack([np.sin(angles), np.cos(angles)], axis=-1).reshape(1536, 128)
    w = session.buffer(wave.nbytes)
    w.write(np.reciprocal(wave))
    inputs = session.buffer(positions.nbytes)
    inputs.write(positions)
    out = session.buffer(expected.nbytes)
    session.kernels[-1](out, inputs, w)
    actual = np.frombuffer(out.read(), "f").reshape(expected.shape)
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-5)


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or not os.getenv("TL_SD_PREPARED") or not os.getenv("TL_SD_GOLDEN"),
    reason="requires device, prepared weights and golden captures",
)
def test_fused_joint_device():
    import torch
    from test_motion import frozen

    params = torch.load(os.environ["TL_SD_PREPARED"], map_location="cpu", mmap=True, weights_only=True)["tilelang_weights"]
    b = Heads(params, 6 if os.getenv("DSP_ARCH") == "v79" else 4)
    with Session(b.program.lower() + [(short_kernel(), [0]), (angle_kernel(), [0])]) as session:
        check_short(session)
        b.bind(session)
        for i in (0, 3):
            with np.load(Path(os.environ["TL_SD_GOLDEN"]) / f"{i:03}.npz") as g:
                frozen(b, g, i)
                check_history(b, g, i)
        check_full_queue(b)
        check_angles(session)
