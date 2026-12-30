"""The optional board kernels consume exactly the panels generated at export."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from sparsedrive import image_c3, image_tap6


def test_accumulator_panels(monkeypatch):
    from types import SimpleNamespace

    layer = SimpleNamespace(source="x", name="y", add="skip")
    quant = {"x": (1.0, 0), "y": (1.0, 0), "skip": (1.0, 0)}
    w = np.random.default_rng(13).integers(-127, 128, size=(512, 128))
    monkeypatch.setattr(image_c3, "read_layer", lambda *args: (w / 254, np.zeros(512)))
    raw = np.frombuffer(image_c3.expansion(layer, None, quant), np.int8).reshape(8, -1)
    code = raw[:, :-1024].reshape(8, 8, 2, 8, 32, 4).transpose(0, 2, 4, 1, 3, 5).reshape(512, 256)
    np.testing.assert_array_equal(code[:, :128], w)
    np.testing.assert_array_equal(code[:, 128:], np.tile(127 * np.eye(64), (8, 2)))


def test_refit_removed_tap(monkeypatch, tmp_path):
    # Copy each centre channel to the corresponding channel above it.
    # The fit should recover the centre identity using tap 1 alone.
    np.save(tmp_path / "p2_samples.npy", np.empty(0))
    cov = np.eye(2304)
    for i in range(256):
        cov[256 + i, 1024 + i] = cov[1024 + i, 256 + i] = 1
    monkeypatch.setattr(image_tap6, "moments", lambda *args: (np.zeros(2304), cov))
    raw = image_tap6.refit(image_tap6.identity(), tmp_path, 0)
    assert raw.size == 397312
    code = raw[:-4096].view(np.int8).reshape(4, 48, 2, 8, 32, 4).transpose(0, 2, 4, 1, 3, 5).reshape(256, -1)
    np.testing.assert_array_equal(code[:, :256], 127 * np.eye(256))
    assert not code[:, 256:].any()


def test_board_camera_options():
    from tilelang.hexagon.runtime.env import current_environment
    from tilelang.hexagon.runtime.session import lower_kernels
    from sparsedrive.image_packed import packed_kernels

    if current_environment().get("HEXAGON_DSP_ARCH") != "v73":
        with pytest.raises(ValueError, match="v73"):
            packed_kernels(tap6=True)
        with pytest.raises(ValueError, match="v73"):
            packed_kernels(c3_accum=True)
        return
    kernels = packed_kernels(tap6=True, c3_accum=True)
    (_, c3, blocks, _), (_, p2, filters, _) = lower_kernels([kernels[2], kernels[-1]])
    assert tuple(blocks[2].shape) == (4, 356352)
    assert "hmx_gemm_int_requant<true, true, 64, 0, 64, 128, 128>(64, 64, 256," in c3
    assert tuple(filters[3].shape) == (397312,)
    assert p2.count("hmx_gemm_int_requant<true, true>(64, 256, 1536,") == 2
    assert "64, 256, 2304," not in p2


@pytest.mark.skipif(
    os.getenv("TL_HEXAGON_DEVICE_TEST") != "1" or os.getenv("HEXAGON_DSP_ARCH") != "v73" or not os.getenv("TL_SD_TAP6_DATA"),
    reason="requires a v73 device and the training views and patches for P2",
)
def test_camera_options_device():
    from tilelang.hexagon.runtime.session import Session
    from sparsedrive.image_packed import PackedEncoder, packed_kernels

    data = Path(os.environ["TL_SD_TAP6_DATA"])
    ranges = json.loads((data / "encoder" / "byte_ranges.json").read_text())
    rgb = np.load(data / "cal" / "p2_0061_0.npy", allow_pickle=False)
    with Session(packed_kernels(tap6=True, c3_accum=True)) as session:
        encoder = PackedEncoder(session, data / "encoder", ranges, tap6=True, c3_accum=True)
        encoder.rgb.write(rgb)
        for start in (0, 3):
            session.pipeline([op for i in range(start, start + 3) for _, op in encoder.stages(i)], 1)
        result = encoder.arena.read()
    # CPU convolutions with the three omitted weights set to zero and
    # an integer shortcut multiplier of 254, in camera-major P2 to P5 order.
    assert hashlib.sha256(result).hexdigest() == "45c4ea48900f9268450b520c7a13c1310b8165f553104ed3e9ccb7a2a8b4e924"
