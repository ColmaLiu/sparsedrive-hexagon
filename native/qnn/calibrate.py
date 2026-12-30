"""Choose per-layer byte steps based on the pre-add error visible after the skip and ReLU."""

from pathlib import Path
import json
import sys
import numpy as np
from sparsedrive import image
import torch
from torch.nn import functional as F

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
root = Path(sys.argv[1]) / "encoder"
data = json.loads(Path("base_encoding.json").read_text())["activation_encodings"]
layers = [x for x in image.image_graph() if x.name.startswith("c") or x.name == "stem"]
hist = {}
prob = {}
weights = {}


def grid(x, key):
    d = data[key][0]
    return (x / d["scale"]).round_().sub_(d["offset"]).clamp_(0, 255).add_(d["offset"]).mul_(d["scale"])


for l in layers:
    key = "pool" if l.name == "stem" else l.name
    w, b = image.read_layer(root, l)
    sy = data[key][0]["scale"]
    sx = data[l.source][0]["scale"]
    scale = np.maximum(abs(w).max((1, 2, 3)).astype("d") / 127, sy / sx * 2**-18) * sx / sy
    if l.add:
        b = b + sy / 64
    else:
        b = b - np.ldexp(scale, -np.floor(np.log2(scale)).astype("i")) * (sy / 32)
    if key == "pool":
        f, e = np.frexp(scale)
        orig = np.ldexp(np.rint(f * 2048) / 2048, e)
        codes = np.rint(w / (scale * sy)[:, None, None, None])
        b = b + (codes.sum((2, 3)) @ image.RGB_MEAN) * (orig - scale) * sy
    if l.add:
        hist[key] = np.zeros(32768, "d")
        prob[key] = 0
    weights[key] = (torch.from_numpy(w).contiguous(memory_format=torch.channels_last), torch.from_numpy(b.astype("f")))
files = Path("cal.txt").read_text().splitlines()
with torch.inference_mode():
    for i, p in enumerate(files):
        x = np.fromfile(p, "f").reshape(262, 710, 3)
        st = {"rgb": torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0)}
        for l in layers:
            key = "pool" if l.name == "stem" else l.name
            y = F.conv2d(st[l.source], *weights[key], stride=l.stride, padding=l.size // 2 if key != "pool" else 0)
            if key == "pool":
                y = F.max_pool2d(y, 3, 2, 1)
            if l.add:
                skip = st[l.add]
                limit = data[key][0]["max"]
                y.add_(skip).clamp_(0, limit)
                # The closest convolution value needed to preserve the clipped sum.
                z = (y - skip).mul_(1 / limit)
                hist[key] += torch.histc(z, bins=len(hist[key]), min=-4, max=4).numpy()
                prob[key] += int(((y > 0) & (y < limit)).sum())
            if l.relu:
                y.relu_()
            st[key] = grid(y, key)
        if i % 6 == 5:
            print(i + 1, flush=True)
out = {}


def loss(h, edges):
    centers = (np.arange(len(h)) + 0.5) * 4 / len(h)
    moments = [np.cumsum((h * centers**k)[::-1])[::-1] for k in (0, 1, 2)]
    j = np.minimum(len(h) - 1, np.rint(edges * len(h) / 4).astype(int))
    return moments[2][j] - 2 * edges * moments[1][j] + edges**2 * moments[0][j]


for key, h in hist.items():
    # Search an integer zero and positive scale. Estimated in-range MSE is step^2/12.
    z = np.arange(1, 255)[None, :]
    step = np.arange(0.50, 3.401, 0.005)[:, None] / 255
    total = loss(h[:16384][::-1], step * z) + loss(h[16384:], step * (255 - z)) + prob[key] * step**2 / 12
    i, j = np.unravel_index(total.argmin(), total.shape)
    scale = float(step[i, 0] * data[key][0]["max"])
    zero = int(z[0, j])
    out[key + "_conv"] = dict(scale=scale, offset=-zero, min=-zero * scale, max=(255 - zero) * scale, bitwidth=8, is_symmetric="false")
    print(key, round(step[i, 0] * 255, 3), zero, round(scale / data[key + "_conv"][0]["scale"], 3))

# Calibrate the residual pre-add tensors. C3 and C5 use the same measured
# ranges at 16 bits. Other residuals minimize error after skip and clipping.
config = json.loads(Path("base.json").read_text())
activations = config["activation_encodings"]
for key, values in data.items():
    if key in activations:
        continue
    if not key.endswith("_conv"):
        raise ValueError(key)
    v = values[0]
    bits = 16 if key.startswith(("c3", "c5")) else 8
    span = 2**bits - 1
    scale = v["scale"] * 255 / span
    offset = round(v["offset"] * span / 255)
    grid_value = dict(bitwidth=bits, is_symmetric="false", min=scale * offset, max=scale * (span + offset), offset=offset, scale=scale)
    activations[key] = [out.get(key, grid_value) if bits == 8 else grid_value]
Path("encoder.json").write_text(json.dumps(config))
