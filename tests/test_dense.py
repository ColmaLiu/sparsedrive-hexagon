"""Weight layout, camera broadcast and on-chip feed-forward checks."""

import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

import sparsedrive.dense as linear
from sparsedrive.dense import dense, feed_forward, tiles, camera_projection
from sparsedrive import refinement
from sparsedrive.refinement import fused_update, predict_branch
from tilelang.hexagon.runtime.session import Session, lower_kernels


def test_weight_tiles():
    x = np.arange(96 * 128, dtype="i").astype("e").reshape(96, 128)
    y = tiles(x).ravel()
    for n in (0, 1, 31, 32, 95):
        for k in (0, 1, 31, 33, 71, 127):
            i = ((n // 32) * 4 + k // 32) * 1024 + (k % 32 // 2) * 64 + (n % 32) * 2 + k % 2
            assert y[i] == x[n, k]
    with pytest.raises(ValueError):
        tiles(x.astype("f"))


@pytest.mark.parametrize("k", [256, 512])
def test_dense_source(k):
    plain, ffn = lower_kernels([(dense(k, k, 4), [3]), (feed_forward(k, 4), [0])])
    assert "tl_hexagon_hmx_gemm<" in plain[1]
    assert "tl_hexagon_dma_" in plain[1] and "tl_grid_sync" in plain[1]
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in plain[1] and "tl_crouton_copy<" in plain[1]
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in ffn[1]
    assert ffn[1].count("tl_hvx_reduce_rows<TL_REDUCE_SUM") == 4
    assert ffn[1].count("tl_hvx_rsqrt(") == 2
    assert ffn[1].count("tl_hexagon_hmx_gemm<") == (4 if k == 512 else 3)
    assert "tl_crouton_pack_transposed" not in ffn[1]


@pytest.mark.parametrize("rows", [100, 900])
def test_camera_source(rows, monkeypatch):
    ((_, src, *_),) = lower_kernels([(camera_projection(rows, 4), [3])])
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in src and "tl_hexagon_hmx_gemm<" in src
    assert src.count("tl_grid_sync(") == (2 if rows == 100 else 1)
    rng = np.random.default_rng(16)
    x, pos, cam = [rng.normal(size=(n, 256)).astype("f") for n in (rows, rows, 6)]
    base = rows // 64 * 64
    last = np.empty((64, 256), dtype="f")
    monkeypatch.setattr(linear, "T", SimpleNamespace(Parallel=np.ndindex, float32=np.float32))
    linear._camera_inputs.orig_func(last, x, pos, cam, base, rows, 64)
    expected = np.concatenate([x + pos, cam, np.zeros_like(last)])
    np.testing.assert_array_equal(last, expected[base : base + 64])


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_camera_device():
    rng = np.random.default_rng(55)
    shapes = [(100, 9600), (900, 416)]
    kernels = [fn for r, n in shapes for fn in ((camera_projection(r, 4), [3]), (dense(256, n, 4), [3]))]
    with Session(kernels) as session:
        for i, (r, n) in enumerate(shapes):
            kernel, projection = session.kernels[2 * i : 2 * i + 2]
            # One nonzero per output channel makes every product exactly representable.
            x, pos, cam = [rng.integers(-256, 257, (m, 256)).astype("f") / 256 for m in (r, r, 6)]
            bias = rng.integers(-256, 257, n).astype("f") / 256
            weight = np.zeros((n, 256), dtype="e")
            indices = np.arange(n) % 256
            weight[np.arange(n), indices] = 1
            rows = np.concatenate([x + pos, cam])
            expected = rows[:, indices] + bias
            out = session.buffer(expected.nbytes)

            def upload(a):
                buf = session.buffer(a.nbytes)
                buf.write(a)
                return buf

            w, b = upload(tiles(weight)), upload(bias)
            reference = session.buffer(expected.nbytes)
            projection(upload(rows), w, b, reference, r + 6)
            kernel(upload(x), w, b, out, upload(pos), upload(cam))
            actual = out.read()
            assert actual == reference.read()
            # HVX rounds through qfloat when adding the bias. Allow two FP32
            # steps at the maximum magnitude of 3, well below the 1/256 grid.
            np.testing.assert_allclose(np.frombuffer(actual, "f").reshape(-1, n), expected, rtol=0, atol=2**-21)


def test_prediction_source():
    ((_, source, *_),) = lower_kernels([(predict_branch(2, True, 4), [0])])
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in source
    assert source.count("tl_hvx_reduce_rows<TL_REDUCE_SUM") == 2
    assert source.count("tl_hexagon_hmx_gemm<") == 2
    assert "tl_hvx_vec_storeu" in source and "% width_w" not in source


@pytest.mark.parametrize("columns", [32, 64])
def test_box_output(monkeypatch, columns):
    ops = SimpleNamespace(
        alloc_shared=np.empty,
        copy=lambda x, y: np.copyto(y, x),
        serial=range,
        unroll=range,
        if_then_else=lambda cond, x, y: x if cond else y,
    )
    monkeypatch.setattr(refinement, "T", ops)
    monkeypatch.setattr(refinement, "_apply_box", refinement._apply_box.orig_func)
    rng = np.random.default_rng(215)
    anchor = rng.standard_normal((900, 11), dtype="f")
    result = rng.normal(size=(32, 64)).astype("e")
    bias = rng.standard_normal(64, dtype="f")
    scale = rng.uniform(0.1, 2, 11).astype("f")
    pose = np.zeros(32, "f")
    pose[17] = 0.375
    out = np.full((32, 11), np.nan, "f")
    if columns == 32:
        refinement._apply_box(out, result[:, :32].astype("f"), bias, anchor, scale, pose, 896)
    else:
        refinement._box_output.orig_func(out, result, bias, anchor, scale, pose, 896)
    delta = (result[:4, :11] + bias[:11]) * scale
    delta[:, 8:] /= pose[17]
    np.testing.assert_array_equal(out[:4], anchor[896:] + delta)
    assert np.isnan(out[4:]).all()


def test_line_output(monkeypatch):
    ops = SimpleNamespace(alloc_shared=np.empty, copy=lambda x, y: np.copyto(y, x), serial=range, Parallel=range)
    monkeypatch.setattr(refinement, "T", ops)
    rng = np.random.default_rng(216)
    result = rng.standard_normal((32, 64)).astype("e")
    bias = rng.standard_normal(64).astype("f")
    anchor = rng.standard_normal((100, 40)).astype("f")
    scale = rng.uniform(0.1, 2, 40).astype("f")
    out = np.full((32, 40), np.nan, "f")
    refinement._line_output.orig_func(out, result, bias, anchor, scale, 96)
    np.testing.assert_array_equal(out[:4], anchor[96:] + (result[:4, :40].astype("f") + bias[:40]) * scale)
    assert np.isnan(out[4:]).all()


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_prediction_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    rng = np.random.default_rng(614)
    cases = [(1, False, 1), (1, True, 3), (2, True, 40)]
    with Session([(predict_branch(d, n, workers), [0]) for d, n, _ in cases]) as session:
        for fn, (depth, norm, width) in zip(session.kernels, cases, strict=True):
            rows = 131
            x = rng.standard_normal((rows, 256), dtype="f")
            weights = np.stack([tiles(np.eye(256, dtype="e"))] * (2 * depth))
            params = rng.uniform(-0.1, 0.1, (2 * depth, 3, 256)).astype("f")
            params[:, 1] += 1
            head = tiles(np.eye(64, 256, dtype="e"))
            bias = rng.standard_normal(64, dtype="f")
            ref = x
            for i, (b, gain, offset) in enumerate(params):
                ref = np.maximum(ref.astype("e").astype("f") + b, 0)
                if norm and (i + 1) % depth == 0:
                    ref = (ref - ref.mean(1, keepdims=True)) / np.sqrt(ref.var(1, keepdims=True) + 1e-5)
                    ref = ref * gain + offset
            ref = ref[:, :width].astype("e").astype("f") + bias[:width]
            inputs = []
            for item in (x, weights, params, head, bias):
                buf = session.buffer(item.nbytes)
                buf.write(item)
                inputs.append(buf)
            out = session.buffer(ref.nbytes + 128)
            out.write(np.full(ref.size + 32, np.nan, "f"))
            fn(out, *inputs, rows, width)
            data = np.frombuffer(out.read(), "f")
            assert np.isnan(data[ref.size :]).all()
            got = data[: ref.size].reshape(ref.shape)
            assert np.linalg.norm(got - ref) < 0.003 * np.linalg.norm(ref)
            for buf in [out, *inputs]:
                buf.free()


def test_fused_ffn_fits_six_workers():
    ((_, src, *_),) = lower_kernels([(fused_update(900, 3, 6), [0])])
    arena = re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src)
    assert arena and 6 * int(arena[1]) + int(arena[2]) <= 8 * 1024 * 1024
    # Only v73 applies the hidden-layer ReLU on packed half tiles.
    tiled_relu = "tl_vec_max(*(half64*)" in src
    assert tiled_relu == (linear.current_environment().get("HEXAGON_DSP_ARCH") == "v73")


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_feed_forward_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    rng = np.random.default_rng(846)

    def rand(*shape):
        return rng.standard_normal(shape, dtype="f")

    def half(a):
        return a.astype("e").astype("f")

    def norm(a, gamma, beta):
        centered = a - a.mean(axis=1, keepdims=True)
        return centered / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-5) * gamma + beta

    def linear(d, k):
        return (rand(d, k) / np.float32(np.sqrt(k))).astype("e"), rand(d) * 0.05

    def project(a, layer):
        weight, bias = layer
        return half(half(a) @ weight.astype("f").T) + bias

    with Session([(feed_forward(k, workers), [0]) for k in (256, 512)]) as session:
        for k, fn in zip((256, 512), session.kernels, strict=True):
            first, end = (64 if k == 256 else 0), 133
            x, res = rand(end, 256), rand(end, 256)
            gain, shift = 1 + rand(k) * 0.1, rand(k) * 0.03
            gamma, beta = 1 + rand(256) * 0.1, rand(256) * 0.03
            up, down, skip = linear(2 * k, k), linear(256, 2 * k), linear(256, k)
            projection = linear(256, 256)
            a = x if k == 256 else np.concatenate((project(x, projection), res), axis=1)
            a = norm(a, gain, shift)
            act = np.maximum(project(a, up), 0)
            ref = norm(project(act, down) + project(a, skip), gamma, beta)
            inputs = []

            def put(data, inputs=inputs):
                buf = session.buffer(data.nbytes)
                buf.write(data)
                inputs.append(buf)
                return buf

            out = put(np.full((end + 1, 256), np.nan, "f"))
            args = [out, put(x)]
            if k == 512:
                args.append(put(res))
            args.extend([put(gain), put(shift)])
            for weight, bias in (up, down, skip):
                args.extend([put(tiles(weight)), put(bias)])
            args.extend([put(gamma), put(beta)])
            if k == 512:
                args.extend([end, put(tiles(projection[0])), put(projection[1])])
            else:
                args.extend([first, end])
            fn(*args)
            got = np.frombuffer(out.read(), "f").reshape(-1, 256)
            assert np.isnan(got[:first]).all() and np.isnan(got[end:]).all()
            assert np.linalg.norm(got[first:end] - ref[first:]) <= 0.003 * np.linalg.norm(ref[first:])
            for buf in inputs:
                buf.free()
