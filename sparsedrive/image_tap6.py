"""Refit the six P2 filter taps on byte samples from the prepared encoder."""

from pathlib import Path

import numpy as np

TAPS = (1, 2, 3, 5, 7, 8)


def moments(patches, zero):
    """Mean and covariance of the nine neighbours of each interior pixel."""
    if patches.dtype != np.uint8 or patches.shape != (864, 10, 10, 256):
        raise ValueError("Expected 864 P2 input patches of 10 by 10 pixels")
    gram = np.zeros((2305, 2305), np.float64)
    # Form small products in FP32 so we never materialize the full patch matrix.
    x = np.ones((24 * 64, 2305), np.float32)
    for block in np.split(patches, 36):
        windows = np.lib.stride_tricks.sliding_window_view(block, (3, 3), axis=(1, 2))
        x[:, :-1] = windows.transpose(0, 1, 2, 4, 5, 3).reshape(-1, 2304)
        x[:, :-1] -= zero
        gram += x.T @ x
    gram /= gram[-1, -1]
    mean = gram[-1, :-1]
    return mean, gram[:-1, :-1] - np.outer(mean, mean)


def refit(smooth, weights, zero):
    """Regress the original packed filter on the retained inputs, then requantize."""
    mean, cov = moments(np.load(Path(weights) / "p2_samples.npy", allow_pickle=False), zero)
    codes = smooth[:-4096].view(np.int8).reshape(4, 72, 2, 8, 32, 4).transpose(0, 2, 4, 1, 3, 5).reshape(256, 2304)
    word, offset, _, _ = smooth[-4096:].view("<i4").reshape(8, 4, 32).transpose(1, 0, 2).reshape(4, 256)
    scale = np.ldexp(1 + (word & 1023) / 1024.0, (word >> 10) - 24)
    gain = codes.T * scale
    bias = (offset + zero * codes.sum(1)) * scale
    keep = np.arange(2304).reshape(9, 256)[list(TAPS)].ravel()
    fitted = np.linalg.solve(cov[np.ix_(keep, keep)], (cov @ gain)[keep])
    norm = np.maximum(np.max(abs(fitted), axis=0) / 127, 2.0**-18)
    exponent = np.floor(np.log2(norm)).astype(np.int32)
    word = ((exponent + 24) << 10) + np.rint((np.ldexp(norm, -exponent) - 1) * 1024).astype(np.int32)
    actual = np.ldexp(1 + (word & 1023) / 1024.0, (word >> 10) - 24)
    code = np.rint(fitted / actual).clip(-127, 127).astype(np.int8)
    # The input bias already accounts for the HMX rounding convention.
    gain[keep] -= code * actual
    intercept = bias + mean @ gain
    offset = np.rint(intercept / actual - zero * code.sum(0))
    if not np.all(abs(offset) < 2**30) or not np.all(norm < 1):
        raise ValueError("Unrepresentable P2 fit")
    panels = code.T.reshape(4, 2, 32, -1, 8, 4).transpose(0, 3, 1, 4, 2, 5)
    params = np.zeros((8, 4, 32), "<i4")
    params[:, 0] = word.reshape(8, 32)
    params[:, 1] = offset.reshape(8, 32)
    return np.frombuffer(panels.tobytes() + params.tobytes(), np.uint8)


def identity():
    """Use the ordinary P2 output to collect the byte inputs to smoothing."""
    codes = np.zeros((256, 9, 256), np.int8)
    codes[:, 4, :] = 2 * np.eye(256, dtype=np.int8)
    params = np.zeros((8, 4, 32), "<i4")
    params[:, 0] = 23 << 10
    panels = codes.reshape(4, 2, 32, -1, 8, 4).transpose(0, 3, 1, 4, 2, 5)
    return np.frombuffer(panels.tobytes() + params.tobytes(), np.uint8)


def collect(data):
    """Collect twelve 10 by 10 windows per camera in the first two training frames."""
    import json
    from tilelang.hexagon.runtime.env import current_environment
    from tilelang.hexagon.runtime.session import Session
    from .frames import TRAIN
    from .image import PIXELS
    from .image_packed import PackedEncoder, packed_kernels

    if current_environment().get("HEXAGON_DSP_ARCH") != "v73":
        raise ValueError("Collect P2 samples on the v73 board")
    weights = data / "encoder"
    ranges = json.loads((weights / "byte_ranges.json").read_text())
    patches = []
    with Session(packed_kernels()) as session:
        encoder = PackedEncoder(session, weights, ranges)
        encoder.pyr[2][1].write(identity())
        for scene in TRAIN[:6]:
            seed = int(scene) + 101
            for frame in range(2):
                views = np.load(data / "cal" / f"p2_{scene}_{frame}.npy", allow_pickle=False)
                if views.shape != (6, 256, 704, 3) or views.dtype != np.uint8:
                    raise ValueError("Expected six byte RGB views")
                encoder.rgb.write(views)
                for start in (0, 3):
                    session.pipeline([op for i in range(start, start + 3) for _, op in encoder.stages(i)], 1)
                arena = np.frombuffer(encoder.arena.read(), np.uint8).reshape(6, PIXELS, 256)
                for view in arena:
                    image = view[: 64 * 176].reshape(64, 176, 256)
                    for _ in range(12):
                        seed = (1664525 * seed + 1013904223) % 2**32
                        top = (seed >> 8) % 55
                        seed = (1664525 * seed + 1013904223) % 2**32
                        left = (seed >> 8) % 167
                        patches.append(image[top : top + 10, left : left + 10].copy())
    np.save(weights / "p2_samples.npy", np.stack(patches))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    collect(parser.parse_args().data)
