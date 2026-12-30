"""Fused SparseDrive attention with independent projected and masked references."""

import os
import re
from types import SimpleNamespace

import numpy as np
import pytest

from sparsedrive import common
from sparsedrive.attention_fused import detection_attention
from sparsedrive.dense import tiles
from sparsedrive.common import masked_softmax
from sparsedrive.line_attention import line_attention
from tilelang.hexagon import language as T
from tilelang.hexagon.runtime.env import current_environment
from tilelang.hexagon.intrinsics.crouton import make_hmx_output_layout
from tilelang.hexagon.runtime.session import Session, lower_kernels


CASES = [(384, False), (600, False), (900, False), (900, True)]


@pytest.mark.parametrize("workers", [4, 6])
def test_fused_attention_source(workers):
    kernels = lower_kernels([(detection_attention(n, post, workers), [0]) for n, post in CASES])
    for (n, post), (_, src, _, _) in zip(CASES, kernels, strict=True):
        width = (n + 63) // 64 * 64
        arena = re.search(r"tl_vtcm_worker_arenas\((\d+)u, (\d+)u\)", src)
        assert arena and workers * int(arena[1]) + int(arena[2]) <= 8 * 1024 * 1024
        assert "tl_hmx_worker_scope" in src
        assert src.count("tl_grid_sync(") == 2
        assert "sd_attention_product" not in src
        assert src.count("tl_hexagon_hmx_gemm<") == 8
        assert "TL_HEXAGON_IMPORTED_SOURCE" not in src
        assert f"(64, {width}, 64," in src and f"(64, 64, {width}," in src
        assert "tl_crouton_reduce<TL_REDUCE_MAX" in src
        # A compiler with row-sum fusion accumulates the stored probabilities.
        separate = "tl_crouton_reduce<TL_REDUCE_SUM" in src
        fused = "tl_crouton_sum_accumulate(" in src and "tl_crouton_sum_finish(" in src
        assert separate != fused
        assert src.count("tl_hvx_reduce_rows<TL_REDUCE_SUM") == (2 if post else 0)
        arch = current_environment().get("HEXAGON_DSP_ARCH")
        exp = "tl_hvx_exp2_fast(" if arch in ("v73", "v79") else "tl_hvx_exp2("
        before, bank, queries = src.split("tl_grid_sync(")
        assert "tl_hexagon_dma_async_submit(" not in queries
        if arch == "v73" and workers == 4:
            exp = "tl_hvx_exp2_q10("
            # Every worker drains K/V weights before projection. The
            # query and output transfers overlap the bank construction.
            assert before.count("tl_hexagon_dma_async_submit(") == 3
            assert before.rindex("tl_hexagon_dma_async_submit(") < before.index("tl_hexagon_dma_async_wait(")
            assert bank.count("tl_hexagon_dma_async_submit(") == 3
            assert bank.rindex("tl_hexagon_dma_async_submit(") < bank.index("tl_hexagon_hmx_gemm<")
            assert bank.rindex("tl_hexagon_hmx_gemm<") < bank.index("tl_hexagon_dma_async_wait(")
        else:
            assert before.count("tl_hexagon_dma_async_submit(") == 6
            assert "tl_hexagon_dma_async_submit(" not in bank
        assert exp in src
        # K and V both pack column tiles. A fused copy transposes only K.
        if "tl_crouton_bias_tiles<" in src:
            assert src.count("tl_crouton_bias_tiles<false, true, true>") == 1
            assert src.count("tl_crouton_bias_tiles<false, true, false>") == 1
        else:
            assert src.count("tl_crouton_copy<true, true>") >= 2


@pytest.mark.parametrize("shape", [(384, True, 4), (33, False, 4), (600, True, 4), (900, True, 2)])
def test_invalid_fused_attention(shape):
    with pytest.raises(ValueError):
        detection_attention(*shape)


def reference_case(n, post):
    rng = np.random.default_rng(762 + n + post)
    cold = n == 900 and not post

    def rand(*shape):
        return rng.standard_normal(shape, dtype="f")

    def half(x):
        return x.astype("e").astype("f")

    x, pos = rand(900, 256), rand(900, 256)
    key, kp = (x, pos) if n == 900 else (rand(n, 256), rand(n, 256))
    weights, args = [], [x, pos, key, kp]
    for j, (d, k) in enumerate([(512, 512)] * 3 + [(512, 256), (512, 512), (256, 512)]):
        # The previous-frame keys also exercise large negative differences.
        amp = 4 if j < 2 and n == 600 else 1
        w = (rand(d, k) * np.float32(amp / np.sqrt(k))).astype("e")
        b = rand(d) * 0.04
        weights.append((w.astype("f"), b))
        args.extend([tiles(w), b])
    if post:
        gamma, beta = 1 + rand(256) * 0.1, rand(256) * 0.05
        args[-1] = np.concatenate([args[-1], gamma, beta])

    def project(i, a):
        w, b = weights[i]
        return half(half(a) @ w.T) + b

    def heads(i, a):
        return half(project(i, a)).reshape(-1, 8, 64).transpose(1, 0, 2)

    query = np.concatenate([x, pos], axis=1)
    history = np.concatenate([key, kp], axis=1)
    q = heads(0, query)
    k = heads(1, history)
    v = heads(2, history if cold else project(3, key))
    result = []
    for h in range(8):
        scores = half(q[h] @ k[h].T) / 8
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        result.append(half(half(exp) @ v[h]) / exp.sum(axis=1, keepdims=True))
    out = project(5, project(4, np.concatenate(result, axis=1)) + query)
    if post:
        centered = out - out.mean(axis=1, keepdims=True)
        out = centered / np.sqrt(np.mean(centered**2, axis=1, keepdims=True) + 1e-5) * gamma + beta
    mask = np.pad(np.zeros(n, "f"), (0, -n % 64), constant_values=-1e30)
    return args + [mask], int(cold), out


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_fused_detection_attention_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    expected = [reference_case(*case) for case in CASES]
    kernels = [(detection_attention(n, post, workers), [0]) for n, post in CASES]
    if workers == 4:
        kernels.append((detection_attention(900, True, workers, rows=452), [0]))
    with Session(kernels) as session:
        for (_, post), fn, (args, cold, ref) in zip(CASES, session.kernels[: len(CASES)], expected, strict=True):
            output = session.buffer(ref.nbytes)
            output.write(np.full_like(ref, np.nan))
            inputs = []
            for a in args:
                b = session.buffer(a.nbytes)
                b.write(a)
                inputs.append(b)
            fn(output, *inputs, cold)
            got = np.frombuffer(output.read(), "f").reshape(ref.shape)
            assert np.isfinite(got).all()
            assert np.linalg.norm(got - ref) <= 0.005 * np.linalg.norm(ref)
            if post and workers == 4:
                # The suffix uses all keys but only the final 452 queries.
                # Its padded last tile must have the same residual as the
                # corresponding rows of the full query loop.
                suffix = session.buffer(452 * 256 * 4)
                suffix.write(np.full((452, 256), np.nan, "f"))
                queries = [buf.at(448 * 256 * 4) for buf in inputs[:2]]
                session.kernels[-1](suffix, *queries, *inputs[2:], cold)
                assert suffix.read() == got[448:].tobytes()
                suffix.free()
            for buf in [output, *inputs]:
                buf.free()


@pytest.mark.parametrize(
    "depth, width, keys, start", [(32, 128, 33, -1), (64, 640, 600, 576), (64, 960, 900, 896), (64, 384, 384, 0), (64, 960, 900, 0)]
)
def test_masked_probabilities(monkeypatch, depth, width, keys, start):
    # Run the macro's Python body on four rows, including one padded query.
    ops = SimpleNamespace(
        alloc_shared=np.empty,
        copy=lambda x, y: np.copyto(y, x),
        Parallel=lambda *shape: range(shape[0]) if len(shape) == 1 else np.ndindex(shape),
        if_then_else=lambda cond, x, y: x if cond else y,
        float16=np.float16,
        float32=np.float32,
        Cast=lambda dtype, x: np.dtype(dtype).type(x),
        exp2=np.exp2,
        reduce_max=lambda x, y, dim: np.max(x, axis=dim, out=y),
        reduce_sum=lambda x, y, dim: np.sum(x, axis=dim, out=y, dtype="f"),
    )
    monkeypatch.setattr(common, "T", ops)
    scores = np.random.default_rng(78).normal(0, 8, (4, width)).astype("e")
    scores[:, keys:] = 4096
    mask = np.where(np.arange(width) < keys, 0, -1e30).astype("f")
    if start == 0:
        mask[:keys] = np.arange(keys)
        mask[1::3] = -1
        scores[:, mask < 0] = 4096
    inv = np.empty(4, dtype="f")
    p = scores.copy()
    # The sentinel minus a positive peak can reach negative infinity in half precision.
    with np.errstate(over="ignore"):
        masked_softmax.orig_func(p, mask, inv, 4, width, depth, 3, keys, start)
    ref = np.exp(scores[:3, mask >= 0].astype("d") / np.sqrt(depth))
    ref /= ref.sum(axis=1, keepdims=True)
    assert inv[-1] == 0 and np.all(p[:, mask < 0] == 0)
    assert np.linalg.norm(p[:3, mask >= 0] * inv[:3, None] - ref) < 0.002 * np.linalg.norm(ref)


@pytest.mark.parametrize("workers", [4, 6])
def test_line_softmax_source(workers):
    ((_, src, *_),) = lower_kernels([(line_attention(False, workers), [0])])
    assert "sd_attention_softmax" not in src
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in src and src.count("tl_grid_sync(") == 2
    assert "tl_hvx_reduce_rows<TL_REDUCE_MAX" in src and "tl_hvx_reduce_rows<TL_REDUCE_SUM" in src
    q10 = workers == 4 and current_environment().get("HEXAGON_DSP_ARCH") == "v73"
    assert ("tl_hvx_exp2_q10(" if q10 else "tl_hvx_exp2(") in src


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_line_mask_device():
    @T.prim_func
    def softmax(
        x: T.Tensor((128, 128), "float16"),
        mask: T.Tensor((128,), "float32"),
        y: T.Tensor((128, 128), "float16"),
        inv: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(1):
            scores = T.alloc_shared((128, 128), "float16")
            T.annotate_layout({scores: make_hmx_output_layout(scores)})
            T.copy(x, scores)
            masked_softmax(scores, mask, inv, 128, 128, 32, 100, 100)
            T.copy(scores, y)

    rng = np.random.default_rng(981)
    with Session([(softmax, [2, 3])]) as session:
        for n in (33, 100):
            scores = rng.normal(0, 8, (128, 128)).astype("e")
            # Every padded logit would dominate if it reached the maximum.
            scores[:, n:] = 4096
            mask = np.where(np.arange(128) < n, 0, -1e30).astype("f")
            out, inv = session.kernels[0](scores, mask)
            exp = out.numpy().astype("f")
            assert np.all(exp[:100, n:] == 0)
            assert np.all(inv.numpy()[100:] == 0)
            p = exp[:100, :n] * inv.numpy()[:100, None]
            live = scores[:100, :n].astype("f")
            weights = np.exp((live - live.max(axis=1, keepdims=True)) / np.sqrt(np.float32(32)))
            ref = weights / weights.sum(axis=1, keepdims=True)
            assert np.linalg.norm(p - ref) < 0.002 * np.linalg.norm(ref)
