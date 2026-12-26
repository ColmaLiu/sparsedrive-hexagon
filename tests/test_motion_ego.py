"""Compare ego convolutions with padded, channel-first convolutions."""

import os

import numpy as np
import pytest

from sparsedrive.motion_ego import ego_kernel, ego_weights
from tilelang.hexagon.runtime.session import Session


def example():
    import torch
    from torch.nn.functional import conv2d

    rng = np.random.default_rng(179)
    x = rng.normal(size=(8, 22, 256)).astype("e")
    y = torch.from_numpy(x).float().permute(2, 0, 1)[None]
    args = [np.zeros(256, "f"), x]
    for stride in (1, 2):
        w = (rng.standard_normal((256, 256, 3, 3)) / 48).astype("e")
        b = (rng.standard_normal(256) / 16).astype("f")
        args.extend((ego_weights(w), b))
        product = conv2d(y, torch.from_numpy(w).float(), padding=1, stride=stride)
        y = product.half().float() + torch.from_numpy(b)[None, :, None, None]
        if stride == 1:
            y = y.half().float()
    expected = y.relu().mean((0, 2, 3)).numpy()
    return args, expected


def test_ego_reference():
    args, expected = example()
    x = args[1]
    for stride, (w, b) in enumerate(((args[2], args[3]), (args[4], args[5])), 1):
        padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(0, 1))[::stride, ::stride]
        matrix = windows.transpose(0, 1, 3, 4, 2).reshape(-1, 2304)
        weight = w.reshape(8, 72, 16, 32, 2).transpose(0, 3, 1, 2, 4).reshape(256, 2304)
        result = (matrix.astype("f") @ weight.astype("f").T).astype("e").astype("f") + b
        x = result.reshape(8 // stride, 22 // stride, 256)
        if stride == 1:
            x = x.astype("e")
    np.testing.assert_allclose(np.maximum(0, x).mean((0, 1)), expected, atol=0.0003)


@pytest.mark.skipif(os.getenv("TL_HEXAGON_DEVICE_TEST") != "1", reason="requires Hexagon")
def test_ego_device():
    workers = 6 if os.getenv("DSP_ARCH") == "v79" else 4
    args, expected = example()
    with Session([(ego_kernel(workers), [0])]) as s:
        bufs = [s.buffer(a.nbytes) for a in args]
        for buf, a in zip(bufs, args, strict=True):
            buf.write(a)
        s.kernels[0](*bufs)
        np.testing.assert_allclose(np.frombuffer(bufs[0].read(), "f"), expected, atol=0.001, rtol=0.002)
