"""Read the public checkpoint once and export the two graph builders' inputs."""

from pathlib import Path
import sys
import json
import numpy as np


def split_attention(key, value):
    if "attn.in_proj_" not in key:
        yield key, value
        return
    for suffix, part in zip("qkv", np.split(value, 3)):
        yield key.replace("in_proj_", suffix + "."), part


def export(checkpoint, custom):
    import torch

    state = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)["state_dict"]
    heads = {k: t.numpy() for k, t in state.items() if k.startswith("head.")}
    np.savez("models/heads.npz", **heads)
    if not custom:
        return
    for key, value in heads.items():
        if key.startswith(("head.det_head.", "head.map_head.")) and ".instance_bank." not in key:
            for name, part in split_attention(key, value):
                part.astype("f" if "fix_scale" in key else "e").tofile(Path("weights") / name)
    # Match the byte pyramid's four quantization grids exactly on both DSPs.
    data = json.loads(Path("encoder_encoding.json").read_text())["activation_encodings"]
    with open("levels.bin", "wb") as f:
        for name, dtype in (("scale", "<f4"), ("offset", "<i4")):
            np.array([data[f"p{i}"][0][name] for i in range(2, 6)], dtype=dtype).tofile(f)


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2] == "custom")
