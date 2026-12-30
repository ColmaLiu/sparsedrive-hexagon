"""Original-index routing at the 600-object cut."""

from types import SimpleNamespace

import numpy as np
import pytest

from sparsedrive import common, detection_rows, device, refinement
from sparsedrive.attention_fused import selected_queries


@pytest.mark.parametrize("retain", [600, 80, 64])
def test_compact_rows(monkeypatch, retain):
    # Run all four stripes against the same selection, including tied scores
    # and gaps in the prefix used by temporal attention.
    objects = retain == 600
    rows, labels, width = (900, 10, 11) if objects else (100, 3, 40)
    module = detection_rows if objects else refinement
    selection = np.empty(retain, dtype="i")
    loops = SimpleNamespace(
        serial=range,
        unroll=range,
        Parallel=range,
        alloc_local=np.empty,
        alloc_global=lambda shape, dtype, scope: selection,
        clear=lambda x: x.fill(0),
        sync_grid=lambda: None,
        Cast=lambda dtype, x: np.dtype(dtype).type(x),
        float32=np.float32,
        max=max,
    )
    monkeypatch.setattr(common, "T", loops)
    monkeypatch.setattr(common, "_sink", common._sink.orig_func)
    monkeypatch.setattr(module, "T", loops)
    monkeypatch.setattr(module, "top", common.top.orig_func)
    scores = np.random.default_rng(36).integers(-32, 0, size=(rows, labels)).astype("f")
    expected = np.sort(np.argsort(-scores.max(axis=1), kind="stable")[:retain])
    inputs = [np.arange(rows * w, dtype="f").reshape(rows, w) + i for i, w in enumerate((256, width, 256))]
    outputs = [np.empty_like(x[:retain]) for x in inputs]
    slots = np.full(detection_rows.SLOTS if objects else 200, np.nan, dtype="f")
    for worker in range(4):
        if objects:
            detection_rows.compact_objects.orig_func(worker, scores, *inputs, *outputs, slots)
        else:
            refinement._compact_lines.orig_func(worker, scores, *inputs, *outputs, slots, retain)
    np.testing.assert_array_equal(slots[:retain], expected)
    if objects:
        assert slots[600] == np.count_nonzero(expected < 384)
    for x, y in zip(inputs, outputs, strict=True):
        np.testing.assert_array_equal(y, x[expected])


@pytest.mark.parametrize("shape", [(900, False, 600, 4), (384, True, 600, 4), (600, True, 900, 4), (384, False, 600, 6)])
def test_selected_geometry(shape):
    with pytest.raises(ValueError):
        selected_queries(*shape)


def test_selected_schedule_contract(monkeypatch):
    monkeypatch.setattr(device, "validate", lambda _: None)
    for history, cut in ((600, 288), (384, 448)):
        with pytest.raises(ValueError, match="384 history keys"):
            device.Heads({}, 4, history_keys=history, detection_rows=600, cut=cut)
    with pytest.raises(ValueError, match="intermediate"):
        device.Heads({}, 4, history_keys=384, detection_rows=600, cut=288, intermediates=True)
    with pytest.raises(ValueError, match="dual byte board"):
        device.Heads({}, 6, history_keys=384, detection_rows=600, cut=288)


@pytest.mark.parametrize("rows", [288, 312])
def test_split_camera_tail(monkeypatch, rows):
    """Both camera halves must emit all 13 points of the last query."""
    from sparsedrive import sampler

    fn = sampler.cached_byte_sampler(rows, True, 4)
    n = int(fn.buffer_map[fn.params[7]].shape[1]) // 4
    assert n % 64 == 0 and rows * 13 <= n < rows * 13 + 64
    loops = SimpleNamespace(
        serial=range,
        Parallel=range,
        view=lambda x, shape=None, dtype=None: x.reshape(shape) if shape else x.view(dtype),
        alloc_local=np.empty,
        alloc_shared=np.empty,
        float32=np.float32,
        min=min,
        max=max,
        ceildiv=lambda x, y: (x + y - 1) // y,
        if_then_else=lambda cond, x, y: x if cond else y,
        reduce_sum=lambda x, y, dim: np.sum(x, axis=dim, out=y),
    )
    monkeypatch.setattr(sampler, "T", loops)
    points = np.full((6, 3 * n + 32), -1, dtype="i")
    xyz = np.zeros((rows, 39), "f")
    cameras = np.zeros((6, 4, 4), "f")
    cameras[:, :3, 3] = [352, 128, 1]
    for w in range(4):
        sampler._visible.orig_func(points, xyz, cameras, rows, 13, n, True, w, 4, False, False)
    index = np.arange(13 * rows)
    expected = (index // 13 << 16) + index % 13
    for camera in points:
        assert camera[0] + camera[1] == len(index)
        np.testing.assert_array_equal(camera[32 + 2 * n : 32 + 2 * n + len(index)], expected)


@pytest.mark.parametrize("warm,valid", [(False, False), (True, True), (True, False)])
def test_compact_ids_preserve_gaps(monkeypatch, warm, valid):
    from sparsedrive import projection

    loops = SimpleNamespace(
        serial=range,
        if_then_else=lambda c, a, b: a if c else b,
        Cast=lambda dtype, x: np.dtype(dtype).type(x),
        make_tensor_from_addr=lambda data, shape, dtype: np.frombuffer(data, dtype=dtype).reshape(shape),
    )
    monkeypatch.setattr(projection, "T", loops)
    old = np.arange(1201, dtype="i")
    old[-1] = 9573
    pose = np.zeros(32, "f")
    pose[18:20] = valid, warm
    picked = np.sort(np.random.default_rng(42).choice(900, size=600, replace=False))
    ref, got = np.empty(901, "i"), np.empty(601, "i")
    op = projection._assign_ids.orig_func
    op(ref, old, pose, 900, 600)
    op(got, old, pose, 600, 600, picked.astype("f"))
    np.testing.assert_array_equal(got[:600], ref[picked])
    assert got[600] == ref[900]
