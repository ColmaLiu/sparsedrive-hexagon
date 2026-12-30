"""Original-index routing at the 600-object cut."""

from types import SimpleNamespace

import numpy as np
import pytest

from sparsedrive import common, detection_rows, device
from sparsedrive.attention_fused import selected_queries


def test_compact_objects(monkeypatch):
    # Run all four stripes against the same selection, including tied scores
    # and gaps in the prefix used by temporal attention.
    selection = np.empty(600, dtype="i")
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
    monkeypatch.setattr(detection_rows, "T", loops)
    monkeypatch.setattr(detection_rows, "top", common.top.orig_func)
    scores = np.random.default_rng(36).integers(-32, 0, size=(900, 10)).astype("f")
    expected = np.sort(np.argsort(-scores.max(axis=1), kind="stable")[:600])
    inputs = [np.arange(900 * width, dtype="f").reshape(900, width) + i for i, width in enumerate((256, 11, 256))]
    outputs = [np.empty_like(x[:600]) for x in inputs]
    slots = np.full(detection_rows.SLOTS, np.nan, dtype="f")
    for worker in range(4):
        detection_rows.compact_objects.orig_func(worker, scores, *inputs, *outputs, slots)
    np.testing.assert_array_equal(slots[:600], expected)
    inverse = np.full(960, -1)
    inverse[expected] = np.arange(600)
    np.testing.assert_array_equal(slots[detection_rows.INVERSE : detection_rows.INVERSE + 960], inverse)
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
