"""Export the fitted camera encoder and specify QAIRT activation grids."""

import sys
import json
from pathlib import Path
from onnx import helper as H, numpy_helper as N, TensorProto as T, save, checker
from pixels import padded_rgb, corrected
from sparsedrive.image import image_graph, read_layer, quant_range

import numpy as np


def value(name, shape):
    return H.make_tensor_value_info(name, T.FLOAT, shape)


class Graph:
    def __init__(self, name):
        self.name = name
        self.const = []
        self.nodes = []

    def arr(self, name, a):
        self.const.append(N.from_array(np.ascontiguousarray(a, np.float32), name))
        return name

    def op(self, name, op, *inputs, **attrs):
        self.nodes.append(H.make_node(op, inputs, [name], name=name, **attrs))
        return name

    def dump(self, inputs, outputs):
        graph = H.make_graph(self.nodes, self.name, inputs, outputs, initializer=self.const)
        m = H.make_model(graph, producer_name="sdq", opset_imports=[H.make_opsetid("", 13)], ir_version=9)
        checker.check_model(m)
        save(m, "models/" + self.name + ".onnx")


def export(root):
    folder = root / "encoder"
    bounds = json.loads((folder / "byte_ranges.json").read_text())
    g = Graph("encoder")
    A, P = {}, {}

    def activation(name, key):
        low, high = bounds[key]
        bw = 8
        span = 2**bw - 1
        s = (max(high, 0) - min(low, 0)) / span
        z = round(min(low, 0) / s)
        A[name] = [dict(bitwidth=bw, is_symmetric="false", min=s * z, max=s * (span + z), offset=z, scale=s)]

    def weights(name, steps):
        P[name] = [dict(bitwidth=8, is_symmetric="true", min=-128 * s, max=127 * s, offset=0, scale=s) for s in steps]

    activation("rgb", "pixel_rgb")
    for l in image_graph():
        key = "pool" if l.name == "stem" else l.name
        w, b = read_layer(folder, l)
        step, b = corrected(l, w, b, 1 if key == "pool" else quant_range(*bounds[l.source])[0], quant_range(*bounds[key])[0])
        weights(key + "_w", step)
        k = l.size
        pre = key + "_conv" if l.add or l.relu else key
        y = g.op(
            pre,
            "Conv",
            l.source,
            g.arr(key + "_w", w),
            g.arr(key + "_bias", b),
            strides=[l.stride] * 2,
            kernel_shape=[k, k],
            pads=[0 if key == "pool" else k // 2] * 4,
        )
        if l.add:
            skip = l.add
            if key.startswith("l"):
                skip = g.op(
                    key + "_up",
                    "Resize",
                    skip,
                    "",
                    g.arr(key + "_resize", [1, 1, 2, 2]),
                    mode="nearest",
                    coordinate_transformation_mode="asymmetric",
                    nearest_mode="floor",
                )
                activation(skip, l.add)
            y = g.op(key + "_sum" if l.relu else key, "Add", y, skip)
        if l.relu:
            activation(y, key)
            y = g.op(key + "_relu" if key == "pool" else key, "Relu", y)
        if key == "pool":
            activation(y, key)
            y = g.op(key, "MaxPool", y, kernel_shape=[3] * 2, strides=[2] * 2, pads=[1] * 4)
        activation(y, key)
        assert y == key
    g.dump([value("rgb", [1, 3, 262, 710])], [value("p" + str(i + 2), [1, 256, 64 >> i, 176 >> i]) for i in range(4)])

    Path("base.json").write_text(json.dumps(dict(activation_encodings=A, param_encodings=P)))
    samples = sorted((root / "cal").glob("cal_*.raw"))
    if len(samples) != 48:
        raise ValueError("Expected 48 calibration views")
    with open("cal.txt", "w") as log:
        for i, p in enumerate(samples):
            path = f"cal/{i:02d}.raw"
            padded_rgb(p).tofile(path)
            print(path, file=log)


if __name__ == "__main__":
    export(Path(sys.argv[1]))
