"""Map prepared images and fitted weights back to the QNN input grids."""

import numpy as np
from sparsedrive.image import RGB_MEAN, RGB_STD


def padded_rgb(path):
    a = np.fromfile(path, "<f").reshape(256, 704, 3)
    x = np.empty((262, 710, 3), "f")
    x[:] = np.rint(RGB_MEAN)
    x[3:-3, 3:-3] = np.rint(a * RGB_STD + RGB_MEAN)
    if not (x.min() >= 0 and x.max() <= 255):
        raise ValueError(f"Invalid RGB data in {path}")
    return x


def corrected(layer, w, b, sx, sy):
    # Undo the fitted fixed-point rounding offset before importing into QNN.
    step = np.maximum(np.abs(w).max((1, 2, 3)).astype("d") / 127, sy / sx * 2**-18)
    scale = step * sx / sy
    if layer.add:
        b = b + sy / 64
    else:
        b = b - np.ldexp(scale, -np.floor(np.log2(scale)).astype("i")) * (sy / 32)
    if layer.name == "stem":
        f, e = np.frexp(scale)
        orig = np.ldexp(np.rint(f * 2048) / 2048, e) * sy
        code = np.rint(w / step[:, None, None, None])
        b = b + (code.sum((2, 3)) @ RGB_MEAN) * (orig - step)
    return step, b
