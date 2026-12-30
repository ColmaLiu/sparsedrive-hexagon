"""Check the sparse sampler's code generation and real projection data."""

import os
from pathlib import Path

import numpy as np
import pytest

from sparsedrive.sampler import fused_byte_sampler, fused_sampler
from tilelang.hexagon.runtime.session import Session, lower_kernels
from tilelang.hexagon.runtime.sequence import Run


@pytest.mark.parametrize("rows, workers", [(900, 4), (100, 6)])
def test_dma_sampler(rows, workers):
    with pytest.raises(ValueError):
        fused_sampler(10, workers)
    with pytest.raises(ValueError):
        fused_sampler(rows, 5)
    code = lower_kernels([(fused_sampler(rows, workers), [4])])[0][1]
    assert len(fused_sampler(rows, workers).params) == 6
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in code and "while (" in code
    assert "tl_hexagon_dma_async_submit" in code
    assert "tl_hexagon_dma_async_wait(tl_dma_async, 5)" in code
    assert code.count("tl_grid_sync(") == 4


@pytest.mark.skipif(
    os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1" or not os.getenv("TL_SD_GOLDEN"),
    reason="requires a device and frame 003",
)
def test_sampler_golden_device():
    if not os.getenv("TL_SD_HEAD_INPUTS"):
        pytest.fail("Set TL_SD_HEAD_INPUTS to the frame 003 sampler captures described in docs/run.md")
    folder = Path(os.environ["TL_SD_HEAD_INPUTS"])
    golden = Path(os.environ["TL_SD_GOLDEN"])
    with np.load(golden / "003.npz" if golden.is_dir() else golden) as frame:
        image = frame["packed.0"][0].astype("e")
        projection = frame["input.projection_mat"][0]
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    with Session([(fused_sampler(n, workers), [4]) for n in (900, 100)]) as session:
        for fn, n in zip(session.kernels, (900, 100)):
            # The capture stores probabilities, with separable camera and
            # query logits. Recover the two factors without fitting a bias.
            w = np.load(folder / f"w{n}.npy").reshape(n, -1, 6, 4, 8)
            queries = w.sum(axis=2)
            cameras = w.sum(axis=0)
            cameras /= cameras.sum(axis=1, keepdims=True)
            np.testing.assert_allclose(queries[:, :, None] * cameras, w, rtol=5e-5, atol=1e-7)
            factors = np.concatenate([queries, cameras.swapaxes(0, 1)])
            logits = np.log(factors).transpose(0, 2, 1, 3).copy()
            arrays = [image, np.load(folder / f"x{n}.npy"), logits, projection, np.zeros_like(logits[0])]
            expected = np.load(folder / f"yagg{n}.npy")
            args = [session.buffer(a.nbytes) for a in arrays]
            for a, buf in zip(arrays, args):
                buf.write(np.ascontiguousarray(a))
            out = session.buffer(expected.nbytes)
            sample = Run(fn, (*args[:4], out, args[4]))
            session.run_sequence([sample])
            actual = np.frombuffer(out.read(), "f").reshape(expected.shape)
            assert np.linalg.norm(actual - expected) < 0.005 * np.linalg.norm(expected)
            args[3].write(np.zeros_like(projection))
            session.run_sequence([sample])
            assert not np.frombuffer(out.read(), "f").any()
            for buf in [*args, out]:
                buf.free()


def edge_case(byte):
    """One active camera and point per row. Three quarters of the mass falls on invalid views."""
    image = np.empty((89760, 256), "B" if byte else "e")
    quant = np.array([[0.5, 0.25, 0.125, 0.0625], [121, 110, 131, 137]], "f")
    levels = (0, 11264, 14080, 14784, 14960)
    for i in range(4):
        v = (i + 1) * (-1) ** i
        image.reshape(6, 14960, 256)[:, levels[i] : levels[i + 1]] = v / quant[0, i] + quant[1, i] if byte else v
    # Two interior probes, four exact exclusions, two exterior points and two partially padded points.
    uv = np.array(
        [
            [0.5, 0.5],
            [0.25, 0.625],
            [0, 0.5],
            [1, 0.5],
            [0.5, 0],
            [0.5, 1],
            [-0.001, 0.25],
            [1.001, 0.25],
            [1 / 704, 1 / 256],
            [1 - 1 / 704, 1 - 1 / 256],
        ],
        "f",
    )
    xyz = np.zeros((100, 300, 3), "f")
    xyz[3:13, 0, :2] = uv
    xyz[:, :, 2] = 1
    matrix = np.zeros((6, 4, 4), "f")
    matrix[0] = np.diag([704, 256, 1, 1])
    expected = np.zeros((10, 256), "f")
    expected[:2] = -2 / 16
    expected[-2:] = sum((0.5 + 1 / (4 << i)) ** 2 * (i + 1) * (-1) ** i for i in range(4)) / 16
    return image, xyz, matrix, quant, expected


@pytest.mark.parametrize("rows, workers", [(100, 4), (900, 6)])
def test_byte_contract(rows, workers):
    code = lower_kernels([(fused_byte_sampler(rows, workers), [4])])[0][1]
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in code
    assert len(fused_byte_sampler(rows, workers).params) == 7
    # A pair of 32-lane repeats can also be expanded after the product.
    assert "tl_hvx_load_repeat<32," in code or "tl_hvx_repeat_product<32, 128>" in code
    assert "while (" in code and "uint8_t128" in code
    assert "tl_hexagon_dma_async_context<2, 2>" in code
    assert "tl_hexagon_dma_async_wait(tl_dma_async, 1)" in code
    transfers = [line for line in code.splitlines() if "tl_hexagon_dma_async_submit(" in line]
    assert len(transfers) == 4
    for pitch in (176, 88, 44, 22):
        assert any(f"(uint32_t)3072, (uint32_t){pitch * 256}, (uint32_t)3072, (uint32_t)5, 3)" in line for line in transfers)
    assert code.count("tl_grid_sync(") == 4


@pytest.mark.parametrize("factory, rows, workers", [(fused_sampler, 900, 6), (fused_byte_sampler, 100, 4)])
def test_fused_contract(factory, rows, workers):
    code = lower_kernels([(factory(rows, workers), [4])])[0][1]
    assert code.count("tl_hvx_exp(") >= 2
    assert code.count("tl_grid_sync(") == 4
    assert "tl_hexagon_dma_async_submit" in code


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires a device")
def test_sampler_edges_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    formats = (False, True)
    kernels = [(fused_sampler(100, workers, byte=byte), [4]) for byte in formats]
    with Session(kernels) as session:
        for byte, fn in zip(formats, session.kernels):
            image, xyz, matrix, quant, expected = edge_case(byte)
            original = np.full((100, 256), -100, "f")
            # The first point has equal logits on all four levels.
            # Of four equally probable cameras only one is visible.
            bias = np.linspace(-10, 10, 4 * 300 * 8, dtype="f").reshape(4, 300, 8)
            logits = np.full((106, 4, 300, 8), -100, "f")
            logits[:100, :, 0] = 0
            logits[100:104] = bias
            data = [image, xyz, logits, matrix, original, bias]
            if byte:
                data.append(quant)
            params = []
            for x in data:
                b = session.buffer(x.nbytes)
                b.write(x)
                params.append(b)
            session.run_sequence([Run(fn, tuple(params))])
            got = np.frombuffer(params[4].read(), "f").reshape(100, 256)
            np.testing.assert_allclose(got[3:13], expected, atol=2.0e-5, rtol=0.002)
            np.testing.assert_array_equal(got[5:11], 0)
            np.testing.assert_array_equal(got[:3], 0)
            np.testing.assert_array_equal(got[13:], 0)
            for buf in params:
                buf.free()


@pytest.mark.skipif(os.environ.get("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_byte_sampler_channels_device():
    """One hot sample per group, across multiple fully visible row boundaries."""
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    rng = np.random.default_rng(231)
    image = rng.integers(0, 256, (89760, 256), dtype=np.uint8)
    quant = np.array([[0.5, 0.25, 0.125, 0.0625], [0, 255, 3, 140]], "f")
    matrix = np.zeros((6, 4, 4), "f")
    matrix[2] = np.diag([704, 256, 1, 1])
    xyz = np.ones((100, 300, 3), "f")
    xyz[:, :, :2] = -1
    xyz[48:52, :, :2] = 0.5
    # The first group ends mid-vector. The others need its carried lanes.
    xyz[48, :7, 0] = -1
    logits = np.full((106, 4, 300, 8), -100, "f")
    logits[102] = 0
    ref = np.zeros((4, 256), "f")
    for row in range(4):
        for g, point in enumerate((30, 31, 32, 63, 159, 177, 257, 299)):
            level = g % 4
            width, height = 176 >> level, 64 >> level
            x, y = 1 + row, 1 + g % 3
            dx, dy = (0.25, 0.75) if g < 4 else (0.625, 0.375)
            if row == 1 and g < 4:
                # Keep distinct attenuations for neighboring live lanes.
                x, dx = width - 1, (g + 1) / 16
            if row == 3 and g == 7:
                # Last scalar point, at the right edge. The two middle
                # cumulative weights meet at a half step on the byte grid.
                x, y = width - 1, height - 2
                dx, dy = 0.5 - 0.001 * width, 1 - 13.5 / 254
            xyz[row + 48, point, :2] = [(x + dx + 0.5) / width, (y + dy + 0.5) / height]
            logits[row + 48, level, point, g] = 0
            index = 2 * 14960 + (0, 11264, 14080, 14784)[level] + y * width + x
            channels = slice(32 * g, 32 * (g + 1))
            for j, v in enumerate((1 - dy, dy)):
                for i, u in enumerate((1 - dx, dx)):
                    if x + i >= width:
                        continue
                    value = image[index + j * width + i, channels].astype("f")
                    ref[row, channels] += (value - quant[1, level]) * quant[0, level] * u * v

    with Session([(fused_byte_sampler(100, workers), [4])]) as session:
        arrays = (image, xyz, logits, matrix, np.zeros(9600, "f"), quant)
        args = [session.buffer(x.nbytes) for x in arrays]
        for b, x in zip(args, arrays, strict=True):
            b.write(x)
        out = session.buffer(100 * 256 * 4)
        session.kernels[0](*args[:4], out, *args[4:])
        got = np.frombuffer(out.read(), "f").reshape(100, 256)[48:52]
        for g in range(8):
            ch = slice(32 * g, 32 * (g + 1))
            np.testing.assert_allclose(got[:, ch], ref[:, ch], atol=1.6 * quant[0, g % 4], rtol=0)

        # The first half-camera can be completely empty while the second
        # still contains live points. Their bin links must survive.
        xyz[48:50, :, 0] = -1
        xyz[50, :8, 0] = -1
        args[1].write(xyz)
        session.kernels[0](*args[:4], out, *args[4:])
        tail = np.frombuffer(out.read(), "f").reshape(100, 256)[48:52]
        np.testing.assert_array_equal(tail[:2], 0)
        np.testing.assert_array_equal(tail[2:], got[2:])


@pytest.mark.parametrize("points", [13, 300])
def test_factored_distribution(points):
    """Compare the packed factors with a direct softmax over camera, level and point."""
    rng = np.random.default_rng(601)
    bias = rng.normal(size=(4, points, 8)).astype("f")
    logits = rng.normal(size=(9, 4, points, 8)).astype("f") + bias
    q, c = logits[:3], logits[3:]
    full = q[:, None].astype("d") + c[None] - bias
    axes = (1, 2, 3)
    direct = np.exp(full - full.max(axis=axes, keepdims=True))
    direct /= direct.sum(axis=axes, keepdims=True)
    peak = c.max(axis=0)
    camera = np.exp(c - peak)
    query = q + peak - bias
    query = np.exp(query - query.max(axis=(1, 2), keepdims=True))
    mass = (query * camera.sum(0)).sum(axis=(1, 2), keepdims=True)
    packed = (query * (16384 / mass)).astype("e").astype("f")
    actual = packed[:, None] * camera[None].astype("e").astype("f") / 16384
    np.testing.assert_allclose(actual, direct, rtol=0.0012, atol=1.0e-8)
    np.testing.assert_allclose(actual.sum(axis=axes), 1, atol=0.0004)


@pytest.mark.parametrize("rows, project", [(100, True), (900, True), (900, False)])
def test_cached_byte_source(rows, project):
    from sparsedrive.sampler import cached_byte_sampler

    fn = cached_byte_sampler(rows, project, 4)
    assert len(fn.params) == (14 if project else 8)
    code = lower_kernels([(fn, [4])])[0][1]
    assert code.count("tl_hexagon_hmx_gemm<") == (2 if project else 0)
    assert "while (" in code
    # One bit per visible lane. Only boxes also screen the horizontal
    # numerator before doing the perspective divides.
    masks = (1 if rows == 100 else 2) if os.getenv("DSP_ARCH") == "v73" else 0
    assert code.count("tl_hvx_reduce_rows<TL_REDUCE_OR, uint32_t") == masks
    if rows == 100 and os.getenv("DSP_ARCH") == "v73":
        assert code.count("tl_hvx_exp2_fast(") >= 2
    else:
        assert "tl_hvx_exp(" in code and "tl_hvx_exp2_fast(" not in code
    assert "TL_HEXAGON_IMPORTED_SOURCE" not in code
    if os.getenv("DSP_ARCH") == "v73":
        # All four bin fields are packed as whole vectors.
        assert code.count("int32_t32 lanes_") >= 4
        # Both factors share a lane. Scale the two registers before lookup.
        assert "tl_hvx_repeat_product<32, 128>" in code
        assert "tl_hvx_aligned_half_window" not in code
    if project and os.getenv("DSP_ARCH") == "v73":
        assert "tl_hvx_half_madd<true>" in code
        if rows == 100:
            # A scalar 15-point loop is expensive for all 2,000 anchors.
            assert code.count("tl_hvx_store_lanes(") >= 3
    with pytest.raises(ValueError):
        cached_byte_sampler(rows, project, 6)
    with pytest.raises(ValueError):
        cached_byte_sampler(100, False, 4)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or os.getenv("DSP_ARCH") != "v73", reason="requires the four-worker board")
@pytest.mark.parametrize("rows", [900, 100])
def test_cached_projection_device(rows):
    """Compare fused projection and sampling with the standalone kernels."""
    from sparsedrive.dense import camera_projection, tiles
    from sparsedrive.geometry import detection_projection, point_projection
    from sparsedrive.sampler import cached_byte_sampler, _sampler

    det = rows == 900
    p, n = (13, 64) if det else (300, 640)
    rng = np.random.default_rng(392 + rows)

    def values(*shape):
        return rng.uniform(-0.15, 0.15, shape).astype("f")

    kernels = [(fused_byte_sampler(rows, 4), [4]), (cached_byte_sampler(rows, True, 4), [4])]
    if det:
        kernels.extend([(detection_projection(4), [0]), (cached_byte_sampler(rows, False, 4), [4])])
    else:
        kernels.extend([(point_projection(rows, 4), [0]), (camera_projection(rows, 4), [3])])
        # Retain the byte check for the original projection and sampling.
        kernels.append((_sampler(rows, 4, True, True, True), [4]))
    with Session(kernels) as s:

        def upload(x):
            b = s.buffer(x.nbytes)
            b.write(x)
            return b

        def panel(width):
            return upload(tiles(values(width, 256).astype("e")))

        image = upload(rng.integers(256, size=(89760, 256), dtype=np.uint8))
        quant = upload(np.array([[0.012, 0.036, 0.017, 0.027], [0, 93, 128, 255]], "f"))
        x, pos, cam = [upload(values(r, 256)) for r in (rows, rows, 6)]
        anchor = upload(values(rows, 11 if det else 40))
        prior = upload(values(7, 3) if det else values(5))
        weight, bias = panel((p + 1) // 2 * 64), upload(values(p * 32))
        offset, offset_bias = panel(n), upload(values(n))
        xyz = s.buffer(rows * p * 3 * 4)
        logits = s.buffer((rows + 6) * p * 32 * 4)
        ref = s.buffer(rows * 256 * 4)
        out = s.buffer(rows * 256 * 4)
        scratch = upload(np.full((4, ((rows * p + 31) // 32) * 128), -1, "i"))
        raw, fused, first, second, *control = s.kernels
        if det:
            first(xyz, x, offset, offset_bias, anchor, prior, weight, bias, logits, pos, cam)
        else:
            first(xyz, x, offset, offset_bias, anchor, prior)
            second(x, weight, bias, logits, pos, cam)
        # Leave stale records in scratch for the empty frame.
        matrix = np.zeros((6, 4, 4), "f")
        matrix[4] = np.array([[704, 0, 0, 352], [0, 256, 0, 128], [0, 0, 0, 1], [0, 0, 0, 1]], "f")
        proj = upload(matrix)
        cases = ("normal", "empty") if det else ("normal", "one_bin", "empty")
        for case in cases:
            if case == "one_bin":
                # Put all map points in one bin per level. Every row has a
                # 300-record run, including the last one at the list tail.
                matrix[4, :2, :3] = 0
                proj.write(matrix)
            elif case == "empty":
                proj.write(np.zeros_like(matrix))
            raw(image, xyz, logits, proj, ref, bias, quant)
            expected = ref.read()
            assert np.any(np.frombuffer(expected, "f")) == (case != "empty")
            out.write(np.full((rows, 256), np.nan, "f"))
            fused(image, x, pos, proj, out, bias, quant, scratch, cam, anchor, prior, offset, offset_bias, weight)
            if not det:
                # The map softmax now rounds the shifted probabilities to half.
                got = np.frombuffer(out.read(), "f")
                ref_values = np.frombuffer(expected, "f")
                assert np.linalg.norm(got - ref_values) <= 0.002 * np.linalg.norm(ref_values)
                out.write(np.full((rows, 256), np.nan, "f"))
                control[0](image, x, pos, proj, out, bias, quant, scratch, cam, anchor, prior, offset, offset_bias, weight)
            assert out.read() == expected
            if det:
                out.write(np.full((rows, 256), np.nan, "f"))
                second(image, xyz, logits, proj, out, bias, quant, scratch)
                assert out.read() == expected

        if det:
            # Empty vectors, isolated high bits, and a final overlapping vector.
            # The first twelve lanes of the last read must not contribute twice.
            samples = np.zeros((rows * p, 3), "f")
            samples[:, 0] = -1
            selected = [31, 32, 63, -32, -21, -20, -1]
            samples[selected, 0] = np.linspace(-0.35, 0.35, len(selected))
            xyz.write(samples)
            proj.write(matrix)
            raw(image, xyz, logits, proj, ref, bias, quant)
            second(image, xyz, logits, proj, out, bias, quant, scratch)
            expected = ref.read()
            assert np.any(np.frombuffer(expected, "f"))
            assert out.read() == expected
