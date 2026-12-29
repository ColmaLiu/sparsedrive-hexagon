"""Wire format checks for the native frame client."""

import numpy as np
import pytest

from native.check import RECORD, verify


def _archive(records, tokens):
    reference = {"tokens": tokens}
    for i, record in enumerate(records):
        for name in RECORD.names:
            value = record[name]
            if name.endswith("anchor_queue"):
                value = value[:, max(0, 3 - i) :]
            if name.startswith("labels") or name.endswith("period") or name == "instance_ids":
                value = value.astype(np.int64)
            reference[f"{i:03}.{name}"] = value.copy()
    return reference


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
    reference = _archive(records, tokens)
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


@pytest.mark.parametrize("arch,first,later", [("v73", 6, 9), ("v79", 4, 4)])
def test_native_schedule(tmp_path, arch, first, later):
    records = np.zeros(2, dtype=RECORD)
    records.tofile(tmp_path / "outputs.raw")
    (tmp_path / "tokens").write_text("a\nb\n")
    (tmp_path / "arch").write_text(arch)
    reference = _archive(records, ["a", "b"])

    start = "native 0 58" + " 1" * first + "\n"
    recurrent = "native 1 59" + " 1" * (later - 1)
    log = tmp_path / "log"
    log.write_text(start + recurrent + " 1\n")
    assert verify(tmp_path, reference) == [58, 59]
    log.write_text(start + recurrent + "\n")
    with pytest.raises(ValueError, match="schedule"):
        verify(tmp_path, reference)
    log.write_text(start + recurrent + " 40\n")
    with pytest.raises(ValueError, match="DSP item"):
        verify(tmp_path, reference)

    if arch == "v73":
        # Separate RPCs can exceed the limit in aggregate. The cold
        # frame has no groups. The recurrent middle call has no peer waits.
        log.write_text("native 0 65 12 4 21 22 5 1\nnative 1 54 10 5 23 2 1 4 1 5 1\n")
        assert verify(tmp_path, reference) == [65, 54]
        for items in ([20, 20] + [1] * 7, [1] * 3 + [6] * 5 + [10]):
            log.write_text(start + "native 1 59 " + " ".join(map(str, items)) + "\n")
            with pytest.raises(ValueError, match="grouped DSP call"):
                verify(tmp_path, reference)


def test_decoded_range():
    from native.export import decoded_range
    from sparsedrive.resident import Tensor

    # An output arena can begin partway into a shared allocation.
    fields = {
        "rank": Tensor(300, 5, offset=128),
        "objects": Tensor(301, 51, offset=6144),
        "traj": Tensor(300, 150, offset=67584),
        "lines": Tensor(100, 42, offset=247680),
        "paths": Tensor(18, 12, offset=264576),
        "chosen": Tensor(1, 30, offset=265472),
    }
    for tensor in fields.values():
        tensor.pool = "outputs"
    assert decoded_range(fields) == (128, 265472)
    fields["lines"].offset += 128
    with pytest.raises(ValueError, match="lines"):
        decoded_range(fields)
    fields["lines"].offset -= 128
    fields["chosen"].cols = 29  # Still fits in the same final cache line.
    with pytest.raises(ValueError, match="chosen"):
        decoded_range(fields)


def test_board_work_budget():
    from tilelang.hexagon.runtime.session import Session
    from native.export import check_board_calls

    def pair(group=None):
        return Session.Independent([0], [1, 2], group=group)

    group = Session.ListGroup(2, 16, 12)
    plan = [(28, [(1, 2)]), (16, [(1, 2), (1, 2)])]
    calls = [pair(), pair(group), pair()]
    check_board_calls(calls, plan)
    with pytest.raises(ValueError, match="DSP work budget"):
        check_board_calls(calls, [(29, [(1, 2)]), plan[1]])
    for work, wait in ((17, 12), (16, 13)):
        with pytest.raises(ValueError, match="group budget"):
            check_board_calls([pair(), pair(Session.ListGroup(2, work, wait)), pair()], [plan[0], (work, plan[1][1])])
    with pytest.raises(ValueError, match="group budget"):
        check_board_calls(calls, [plan[0], (15, plan[1][1])])
    with pytest.raises(ValueError, match="group boundary"):
        check_board_calls([pair(), pair(), pair()], plan)
    with pytest.raises(ValueError, match="extra"):
        check_board_calls(calls + [pair()], plan)
    with pytest.raises(ValueError, match="Remeasure"):
        check_board_calls(calls[:-1], plan)


@pytest.mark.parametrize("first, counts", [(True, (23, 30)), (False, (23, 29))])
def test_motion_call_plan(first, counts):
    from native.export import board_calls

    def items(exact):
        return [pair for _, group in board_calls(first=first, exact=exact) for pair in group]

    regular, exact = items(False), items(True)
    assert regular[-2] == counts
    assert exact[-2] == tuple(n - 3 for n in counts)
    assert regular[:-2] == exact[:-2] and regular[-1] == exact[-1]
