"""Packing and timing formats for the board comparison, without a device or SDK."""

import hashlib
import struct
import sys
import zlib

import numpy as np
import pytest

from native import check
from native.qnn.custom.crc import add_crc
from native.qnn.pixels import padded_rgb
from native.qnn.weights import split_attention
from sparsedrive.image import RGB_MEAN, RGB_STD


def test_input_grid(tmp_path):
    source = tmp_path / "view.raw"
    rgb = np.zeros((256, 704, 3), np.float32)
    rgb[-1, -1] = [255, 7, 31]
    ((rgb - RGB_MEAN) / RGB_STD).tofile(source)
    grid = padded_rgb(source)
    assert grid.shape == (262, 710, 3)
    assert np.array_equal(grid[3:-3, 3:-3], rgb)
    assert np.all(grid[:3] == [124, 116, 104])
    assert np.all(grid[:, -3:] == [124, 116, 104])


def test_attention_weights():
    w = np.arange(24).reshape(6, 4)
    result = dict(split_attention("a.attn.in_proj_weight", w))
    for j, name in enumerate("qkv"):
        assert np.array_equal(result[f"a.attn.{name}.weight"], w[2 * j : 2 * j + 2])
    assert dict(split_attention("a.bias", w))["a.bias"] is w


def test_crc_includes_updated_header_and_bss():
    binary = bytearray(124)
    binary[:7] = b"\x7fELF\1\1\1"
    struct.pack_into("<HH5I6H", binary, 16, 3, 164, 1, 0, 52, 84, 0, 52, 32, 1, 40, 1, 0)
    struct.pack_into("<8I", binary, 52, 1, 0, 0, 0, 84, 104, 5, 4)
    result = add_crc(binary)
    table = struct.unpack_from("<I", result, 32)[0]
    assert struct.unpack_from("<H", result, 48) == (2,)
    assert struct.unpack_from("<I", result, table + 44) == (0xD3574956,)
    assert result[-16:] == struct.pack("<4sIII", b"SWIV", zlib.crc32(result[:84] + bytes(20)), 0, 0)
    with pytest.raises(ValueError, match="already present"):
        add_crc(result)


@pytest.mark.parametrize("variant", ["stock", "custom"])
def test_qnn_timing(tmp_path, monkeypatch, capsys, variant):
    raw = bytes(check.RECORD.itemsize * 2)
    (tmp_path / "outputs.raw").write_bytes(raw)
    (tmp_path / "tokens").write_text("a\nb\n")
    (tmp_path / "variant").write_text(variant)
    (tmp_path / "arch").write_text("v73")
    log = tmp_path / "log"
    text = "cpu 0 15\ne2e 0 61 21 22\ncpu 1 8\ne2e 1 60 20 22\n"
    log.write_text(text)
    monkeypatch.setattr(
        sys, "argv", ["check", "--qnn", variant, "--warmup", "1", str(tmp_path), "--sha256", hashlib.sha256(raw).hexdigest()]
    )
    check.main()
    result = capsys.readouterr().out
    assert "60.00" in result and "8.00" in result
    log.write_text(text.replace("20 22", "40 1"))
    with pytest.raises(ValueError, match="graph timing"):
        check.main()
    log.write_text(text.replace("cpu 1", "cpu 0"))
    with pytest.raises(ValueError, match="CPU time"):
        check.main()
    log.write_text(text)
    (tmp_path / "outputs.raw").write_bytes(b"x" + raw[1:])
    with pytest.raises(SystemExit):
        check.main()
