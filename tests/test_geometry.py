"""Test the short geometric projections, logits contract and map attention."""

import os

import numpy as np
import pytest

from sparsedrive.geometry import detection_projection, embed_rows, point_projection
from sparsedrive.line_attention import compact_attention, line_attention
from sparsedrive.perception import Perception
from sparsedrive.resident import Program, Tensor
from sparsedrive.dense import tiles
from tilelang.hexagon.runtime.env import current_environment
from tilelang.hexagon.runtime.session import Session, lower_kernels


def test_logits_contract():
    weights = dict(modules={}, frame_graph={})
    with pytest.raises(ValueError):
        Program(weights, 5)
    q = np.ones((2, 4), "f")
    p = Program(weights, 4, quantization=q)
    g = Perception(p)
    points = Tensor(100, 900)
    logits = Tensor(106, 9600)
    bias = Tensor(1, 9600)
    out = g.sample(points, logits, bias)
    assert g.calls == [("", (p.sampler, 100), (p.image, points, logits, p.camera, out, bias, p.quant))]


def test_embedded_source():
    kernels = [embed_rows(16, 4), embed_rows(40, 4), point_projection(900, 4), point_projection(100, 4), line_attention(False, 4)]
    sources = [item[1] for item in lower_kernels([(k, [0]) for k in kernels])]
    for src, count in zip(sources, [2, 2, 1, 1, 6]):
        assert src.count("tl_hexagon_hmx_gemm<") == count
        assert "tl_hexagon_dma_async_submit" in src
    for src in sources[:2]:
        assert "TL_HEXAGON_IMPORTED_SOURCE" not in src and src.count("tl_hvx_rsqrt(") == 2
    for src in sources[2:4]:
        assert "TL_HEXAGON_IMPORTED_SOURCE" not in src and "tl_crouton_copy<" in src
    assert "tl_hvx_sigmoid(" in sources[2] and "tl_hvx_exp(" in sources[2]
    assert ">(32, 640, 256," in sources[3] and "tl_hvx_vec_storeu(" in sources[3]
    assert "tl_hvx_reduce_rows<TL_REDUCE_MAX" in sources[4]
    fused = lower_kernels([(line_attention(True, 4), [0])])[0][1]
    rsqrt = "tl_hvx_rsqrt_fast(" if current_environment().get("HEXAGON_DSP_ARCH") == "v73" else "tl_hvx_rsqrt("
    assert rsqrt in fused and ">(32, 256, 256," in fused
    phone = lower_kernels([(line_attention(False, 6), [0])])[0][1]
    assert ">(4, 4, tl_vtcm_worker_arenas(" in phone and ">(32, 256, 256," in phone


def test_map_compaction_source():
    from sparsedrive.refinement import select_lines

    with pytest.raises(ValueError):
        select_lines(6)
    kernels = [(select_lines(4), [0]), (compact_attention(False, 4), [0])]
    update, attend = [k[1] for k in lower_kernels(kernels)]
    # The last two barriers surround the selector and precede the gather.
    assert update.count("tl_grid_sync(") == 4
    assert attend.count(">(64, 32, 256,") == 3
    assert ">(64, 32, 128," in attend and ">(32, 256, 256," in attend


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or os.getenv("DSP_ARCH") != "v73", reason="requires board")
def test_compact_attention_device():
    rng = np.random.default_rng(640)
    keep = np.sort(rng.choice(100, 64, replace=False))
    x, pos = rng.standard_normal((2, 100, 256), dtype="f")
    weights = np.concatenate([tiles(w) for w in (0.04 * rng.standard_normal((4, 256, 256))).astype("e")])
    bias = rng.standard_normal((4, 256), dtype="f") * 0.02
    with Session([(line_attention(False, 4), [0]), (compact_attention(False, 4), [0])]) as session:

        def put(data):
            buf = session.buffer(data.nbytes)
            buf.write(np.ascontiguousarray(data))
            return buf

        for n in (33, 100):
            old = rng.standard_normal((n, 256), dtype="f")
            mask = np.full(128, -1e30, "f")
            mask[keep[keep < n]] = 0
            full = session.buffer(x.nbytes)
            short = session.buffer(x[keep].nbytes)
            session.kernels[0](full, put(x), put(pos), put(old), put(pos[:n]), put(weights), put(bias), put(mask), n)
            bank = old if n == 33 else old[keep]
            session.kernels[1](
                short, put(x[keep]), put(pos[keep]), put(bank), put(pos[keep]), put(weights), put(bias), put(keep.astype("f")), len(bank)
            )
            assert short.read() == np.frombuffer(full.read(), "f").reshape(100, 256)[keep].tobytes()


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_line_attention_device():
    rng = np.random.default_rng(105)

    def data(*shape):
        return rng.standard_normal(shape, dtype=np.float32)

    w = (data(4, 256, 256) * 0.04).astype("e")
    bias = data(4, 256) * 0.02
    packed = np.concatenate([tiles(a) for a in w])
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(line_attention(post, workers), [0]) for post in (False, True)]) as session:

        def put(a):
            b = session.buffer(a.nbytes)
            b.write(a)
            return b

        params = put(packed)
        b = put(bias)
        x, pos = data(100, 256), data(100, 256)
        for n in (33, 100):
            key, kp = data(n, 256), data(n, 256)
            out = session.buffer(x.nbytes)
            mask = np.where(np.arange(128) < n, 0, -1.0e30).astype("f")
            session.kernels[0](out, put(x), put(pos), put(key), put(kp), params, b, put(mask), n)
            got = np.frombuffer(out.read(), "f").reshape(x.shape)

            def half(v):
                return v.astype("e").astype("f")

            def project(j, v):
                return half(half(v) @ w[j].astype("f").T) + bias[j]

            def heads(j, v):
                return half(project(j, v)).reshape(-1, 8, 32).transpose(1, 0, 2)

            q, k, v = heads(0, x + pos), heads(1, key + kp), heads(2, key)
            scores = half(q @ k.transpose(0, 2, 1)) / np.float32(np.sqrt(32.0))
            exp = np.exp(scores - scores.max(axis=2, keepdims=True))
            z = half(half(exp) @ v) / exp.sum(axis=2, keepdims=True)
            ref = project(3, z.transpose(1, 0, 2).reshape(100, 256)) + x
            assert np.linalg.norm(got - ref) < 0.003 * np.linalg.norm(ref)
            if n == 100:
                gain, shift = data(256), data(256)
                affine = put(np.vstack([bias, gain, shift]))
                session.kernels[1](out, put(x), put(pos), put(key), put(kp), params, affine, put(mask), n)
                actual = np.frombuffer(out.read(), "f").reshape(x.shape)
                centered = got - got.mean(axis=1, keepdims=True)
                expected = centered / np.sqrt((centered**2).mean(axis=1, keepdims=True) + 1e-5) * gain + shift
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_projected_points_device():
    rng = np.random.default_rng(12)

    def data(*shape):
        return rng.uniform(-0.5, 0.5, shape).astype("f")

    with Session([(point_projection(n, 4), [0]) for n in (100, 900)]) as s:

        def put(x):
            buf = s.buffer(x.nbytes)
            buf.write(x)
            return buf

        for kernel, (n, d, p, c) in zip(s.kernels, [(100, 40, 300, 640), (900, 11, 13, 64)]):
            x, a, b = data(n, 256), data(n, d), data(c)
            w = (data(c, 256) * 0.08).astype("e")
            if n == 900:
                b[:3] = [-100, 0, 100]
            offsets = (x.astype("e").astype("f") @ w.astype("f").T).astype("e").astype("f") + b
            ref = np.empty((n, p, 3), "f")
            if n == 100:
                prior = data(5)
                ref[:, :, :2] = np.repeat(a.reshape(n, 20, 2), 15, axis=1) + offsets[:, :600].reshape(n, p, 2)
                ref[:, :, 2] = np.tile(np.repeat(prior, 3), 20)
            else:
                prior = data(7, 3)
                ref[:, :7] = prior
                with np.errstate(over="ignore"):
                    ref[:, 7:] = 1 / (1 + np.exp(-offsets[:, :18].reshape(n, 6, 3))) - 0.5
                ref *= np.exp(a[:, None, 3:6])
                left, right = ref[:, :, 0].copy(), ref[:, :, 1].copy()
                ref[:, :, 0] = left * a[:, 7, None] - right * a[:, 6, None]
                ref[:, :, 1] = left * a[:, 6, None] + right * a[:, 7, None]
                ref += a[:, None, :3]
            out = s.buffer(ref.nbytes)
            kernel(out, put(x), put(tiles(w)), put(b), put(a), put(prior))
            got = np.frombuffer(out.read(), "f").reshape(ref.shape)
            np.testing.assert_allclose(got, ref, rtol=0.001, atol=0.002)


def test_sampler_softmax_targets():
    from sparsedrive.sampler import fused_byte_sampler

    src = lower_kernels([(fused_byte_sampler(900, 4), [4])])[0][1]
    # Both the camera and query factors reduce across all views before projection.
    phases = src.split("tl_grid_sync(")
    assert "tl_hvx_exp(" in phases[0] and "tl_hvx_exp(" in phases[1]


@pytest.mark.parametrize("rows,branches", [(900, 3), (900, 1), (900, 2), (100, 1), (100, 2), (80, 1), (80, 2)])
def test_update_source(rows, branches):
    from sparsedrive.refinement import fused_update

    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    src = lower_kernels([(fused_update(rows, branches, workers), [0])])[0][1]
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in src
    assert src.count("tl_hexagon_hmx_gemm<") == (10 if rows == 900 else 8)
    # The second barrier is reached by all workers on the first stripe.
    first, ffn, tail = src.split("tl_grid_sync(")
    assert first.count("tl_hexagon_dma_async_submit(") == 4
    assert ffn.count("tl_hexagon_dma_async_submit(") == 3
    assert ffn.rindex("tl_hexagon_dma_async_submit(") < ffn.index("tl_hexagon_hmx_gemm<")
    assert ffn.rindex("tl_hvx_rsqrt(") < ffn.index("tl_hexagon_dma_async_wait(")
    assert tail.count("tl_hexagon_hmx_gemm<") == (6 if rows == 900 else 4)
    assert "outputs" in ffn and "outputs" not in tail


def test_invalid_update():
    from sparsedrive.refinement import fused_update

    for rows, branches in ((900, 0), (100, 3), (80, 3), (81, 1)):
        with pytest.raises(ValueError):
            fused_update(rows, branches, 4)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_fused_boxes_device():
    """Check all box outputs and the unmodified FFN result on a partial final tile."""
    from sparsedrive.dense import anchor_embedding, feed_forward
    from sparsedrive.refinement import fused_update

    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    rng = np.random.default_rng(617)

    def floats(*shape):
        return rng.standard_normal(shape).astype("f")

    def weights(n, k):
        return tiles((floats(n, k) * 0.02).astype("e"))

    # Each branch sees two rounds of ReLU and layer norm. The extra
    # identity before each regression ReLU leaves positive values alone.
    identity = tiles(np.eye(256, dtype="e"))
    affine = np.zeros((8, 3, 256), "f")
    affine[:, 1] = 1
    pose = np.zeros(32, "f")
    pose[17] = 0.5
    pos = floats(900, 256)
    anchor = floats(900, 11)
    ffn = [
        floats(900, 256),
        floats(900, 256),
        np.ones(512, "f"),
        np.zeros(512, "f"),
        weights(1024, 512),
        floats(1024),
        weights(256, 1024),
        floats(256),
        weights(256, 512),
        floats(256),
        np.ones(256, "f"),
        np.zeros(256, "f"),
    ]
    projection = [weights(256, 256), floats(256)]
    box = [
        pos,
        anchor,
        np.stack([identity] * 8),
        affine,
        np.stack([tiles(np.eye(64, 256, dtype="e"))] * 3),
        np.zeros((3, 64), "f"),
        np.ones(11, "f"),
        pose,
    ]
    encoder = []
    for size in (128, 32, 32, 64):
        encoder.extend((np.stack([weights(size, size) for _ in range(4)]), floats(12, size)))
    with Session([(feed_forward(512, workers), [0]), (fused_update(900, 3, workers), [0]), (anchor_embedding(workers), [0])]) as s:

        def upload(v):
            b = s.buffer(v.nbytes)
            b.write(v)
            return b

        params = list(map(upload, ffn))
        proj = list(map(upload, projection))
        baseline, feature, out, cls, quality = [upload(np.full((900, n), np.nan, "f")) for n in (256, 256, 11, 10, 2)]
        s.kernels[0](baseline, *params, 900, *proj)
        vectors = np.stack([ffn[7], ffn[9], ffn[10], ffn[11], projection[1]])
        packed = [*params[:7], params[8], proj[0], upload(vectors)]
        encoded = s.buffer(900 * 256 * 4)
        panels = upload(np.concatenate([w.ravel() for w in encoder[::2]]))
        affine = upload(np.concatenate([v.ravel() for v in encoder[1::2]]))
        s.kernels[1](feature, *packed, out, cls, quality, *map(upload, box), encoded, panels, affine)
        expected = upload(np.full((900, 256), np.nan, "f"))
        s.kernels[2](expected, out, *map(upload, encoder), 900)
        assert np.isfinite(np.frombuffer(encoded.read(), "f")).all()
        assert encoded.read() == expected.read()
        assert feature.read() == baseline.read()
        x = np.frombuffer(feature.read(), "f").reshape(900, 256)
        assert np.isfinite(x).all()

        def reference(t):
            for _ in range(2):
                t = np.maximum(t.astype("e").astype("f"), 0)
                t = (t - t.mean(1, keepdims=True)) / np.sqrt(t.var(1, keepdims=True) + 1e-5)
            return t.astype("e").astype("f")

        embedded = reference(x + pos)
        delta = embedded[:, :11].copy()
        delta[:, 8:] *= 2
        for buf, ref in ((out, anchor + delta), (cls, reference(x)[:, :10]), (quality, embedded[:, :2])):
            actual = np.frombuffer(buf.read(), "f").reshape(ref.shape)
            assert np.isfinite(actual).all()
            assert np.linalg.norm(actual - ref) < 0.003 * np.linalg.norm(ref)


def test_detection_projection_source():
    for workers in (4, 6):
        ((_, src, *_),) = lower_kernels([(detection_projection(workers), [0])])
        assert src.count("tl_grid_sync(") == 1 and src.count("tl_hexagon_dma_async_submit(") == 2
        assert src.count("tl_hexagon_hmx_gemm<") == 2
        rows = 32 if workers == 6 else 64
        assert f">({rows}, 416, 256," in src
        assert "TL_HEXAGON_IMPORTED_SOURCE" not in src and "tl_crouton_copy<" in src
        assert "tl_hvx_sigmoid(" in src and "tl_hvx_exp(" in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_detection_projection_device():
    """Compare both complete outputs, including the six camera rows in the final tile."""
    from sparsedrive.dense import camera_projection

    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    rng = np.random.default_rng(901)
    kernels = [(point_projection(900, workers), [0]), (camera_projection(900, workers), [3]), (detection_projection(workers), [0])]

    def data(*shape):
        return rng.uniform(-0.5, 0.5, shape).astype("f")

    with Session(kernels) as s:

        def upload(values):
            buf = s.buffer(values.nbytes)
            buf.write(values)
            return buf

        features = data(900, 256)
        x = upload(features)
        offsets = [upload(tiles(data(64, 256).astype("e"))), upload(data(64)), upload(data(900, 11)), upload(data(7, 3))]
        weight, bias = data(416, 256).astype("e"), data(416)
        logits = [upload(tiles(weight)), upload(bias)]
        position, camera = data(900, 256), data(6, 256)
        pos, cam = upload(position), upload(camera)
        a, b = [s.buffer(900 * 39 * 4) for _ in range(2)]
        c, d = [s.buffer(906 * 416 * 4) for _ in range(2)]
        b.write(np.full((900, 39), np.nan, "f"))
        d.write(np.full((906, 416), np.nan, "f"))
        s.kernels[0](a, x, *offsets)
        s.kernels[1](x, *logits, c, pos, cam)
        s.kernels[2](b, x, *offsets, *logits, d, pos, cam)
        result = b.read()
        assert np.isfinite(np.frombuffer(result, "f")).all()
        assert a.read() == result

        # The two input packers can round a query to adjacent half values.
        query = np.vstack((features + position, camera)).astype("e").astype("f")
        ref = (query @ weight.astype("f").T).astype("e").astype("f") + bias
        for buf in (c, d):
            actual = np.frombuffer(buf.read(), "f").reshape(ref.shape)
            np.testing.assert_allclose(actual, ref, rtol=0.001, atol=0.002)
            assert np.linalg.norm(actual - ref) < 0.0005 * np.linalg.norm(ref)
