"""Static one-view graph for the eval path in SparseDrive small stage 2.

ResNet/FPN semantics match mmdet 2.28.2 backbones/resnet.py + necks/fpn.py.
Use numpy BN folding in float64 with one final cast at each convolution.
"""

import numpy as np
from onnx import helper as H, numpy_helper as N, TensorProto as T, save, checker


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

    def conv(self, name, x, w, b, s=1):
        k = w.shape[2]
        return self.op(
            name, "Conv", x, self.arr(name + "_w", w), self.arr(name + "_b", b), strides=[s, s], pads=[k // 2] * 4, kernel_shape=[k, k]
        )

    def dump(self, inputs, outputs):
        graph = H.make_graph(self.nodes, self.name, inputs, outputs, initializer=self.const)
        m = H.make_model(graph, producer_name="sdq", opset_imports=[H.make_opsetid("", 13)], ir_version=9)
        checker.check_model(m)
        save(m, "models/" + self.name + ".onnx")


def image():
    g = Graph("image")
    state = np.load("models/image.npz")

    def bn(x, name, norm, stride=1, relu=True):
        def v(key):
            return state["img_backbone." + key].astype("d")

        scale = v(norm + ".weight") / np.sqrt(v(norm + ".running_var") + 1e-5)
        w = v(name + ".weight") * scale[:, None, None, None]
        b = v(norm + ".bias") - v(norm + ".running_mean") * scale
        name = name.replace(".", "_")
        x = g.conv(name, x, w, b, stride)
        return g.op(name + "_relu", "Relu", x) if relu else x

    stem = bn("rgb", "conv1", "bn1", 2)
    x = g.op("pool", "MaxPool", stem, kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4)
    lateral = []

    def neck(kind, i, x, name):
        path = f"img_neck.{kind}_convs.{i}.conv."
        return g.conv(name, x, state[path + "weight"], state[path + "bias"])

    for i, n in enumerate([3, 4, 6, 3]):
        for j in range(n):
            prefix = f"layer{i + 1}.{j}."
            tag = f"c{i + 2}_{j}"
            stride = 2 if j == 0 and i > 0 else 1
            residual = x if j else bn(x, prefix + "downsample.0", prefix + "downsample.1", stride, False)
            x = bn(x, prefix + "conv1", prefix + "bn1")
            x = bn(x, prefix + "conv2", prefix + "bn2", stride)
            x = bn(x, prefix + "conv3", prefix + "bn3", 1, False)
            x = g.op(tag, "Relu", g.op(tag + "_add", "Add", x, residual))
        lateral.append(neck("lateral", i, x, f"lat{i + 2}"))
    for i in range(2, -1, -1):
        up = g.op(
            f"up{i}",
            "Resize",
            lateral[i + 1],
            "",
            g.arr(f"scale{i}", [1, 1, 2, 2]),
            mode="nearest",
            coordinate_transformation_mode="asymmetric",
            nearest_mode="floor",
        )
        lateral[i] = g.op(f"p{i + 2}_sum", "Add", lateral[i], up)
    outputs = [value(neck("fpn", i, x, f"p{i + 2}"), [1, 256, 64 >> i, 176 >> i]) for i, x in enumerate(lateral)]
    g.dump([value("rgb", [1, 3, 256, 704])], outputs)


if __name__ == "__main__":
    image()
