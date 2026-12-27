"""Wire format checks for the native frame client."""

import numpy as np
import pytest

from native.check import RECORD, verify


def test_native_record(tmp_path):
    # A negative ID and one beyond float32's consecutive integer range.
    records = np.zeros(5, dtype=RECORD)
    records["instance_ids"][:, :2] = [-1, 16777217]
    records["anchor_queue"][:, :, :, 0] = np.arange(4)
    records.tofile(tmp_path / "outputs.raw")
    tokens = list("abcde")
    (tmp_path / "tokens").write_text("\n".join(tokens))
    log = "".join(f"native {i} 81.5 9 2.1\n" for i in range(5))
    (tmp_path / "log").write_text(log)
    reference = {"tokens": tokens}
    for i, record in enumerate(records):
        for name in RECORD.names:
            value = record[name]
            if name.endswith("anchor_queue"):
                value = value[:, max(0, 3 - i) :]
            if name.startswith("labels") or name.endswith("period") or name == "instance_ids":
                value = value.astype(np.int64)
            reference[f"{i:03}.{name}"] = value.copy()
    assert verify(tmp_path, reference) == [81.5] * 5

    (tmp_path / "log").write_text(log.replace("2.1", "40"))
    with pytest.raises(ValueError, match="DSP item"):
        verify(tmp_path, reference)
    records["scores_3d"][2, 0] = -0.0
    records.tofile(tmp_path / "outputs.raw")
    with pytest.raises(ValueError, match="002.scores_3d"):
        verify(tmp_path, reference)
    (tmp_path / "tokens").write_text("a")
    with pytest.raises(ValueError, match="record count"):
        verify(tmp_path, reference)
