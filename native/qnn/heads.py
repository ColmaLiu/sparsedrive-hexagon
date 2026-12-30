"""Export static ONNX blocks for the recurrent stage-2 decoder. Shapes omit batch=1.
All graph boundaries are matrices to make physical tensor order explicit.
"""

import sys
import numpy as np
import onnx
from onnx import helper as H, numpy_helper as NH

S = np.load("models/heads.npz")
D = "head.det_head."
M = "head.map_head."
J = "head.motion_plan_head."


def val(n, sh):
    return H.make_tensor_value_info(n, onnx.TensorProto.FLOAT, sh)


class Graph:
    def __init__(self, name, prefix):
        self.name = name
        self.pre = prefix
        self.nodes = []
        self.c = []
        self.ins = {}
        self.outs = {}

    part = None

    def arg(self, k, *dims):
        if self.part and k in ("x", "a", "temp", "ta", "mask"):
            b, e = self.part
            w = 4 if k in ("temp", "ta") else 1
            self.ins[k] = [151 * w, *dims[1:]]
            return self.sl(k, b * w, e * w, 0)

        self.ins[k] = list(dims)
        return k

    def out(self, k, x, *dims):
        if self.part:
            self.collected[k] = x
            return
        # Name the producing node's output, including internal consumers.
        assert x not in self.ins and x not in self.outs
        for node in self.nodes:
            if node.output[0] == x:
                node.output[0] = k
            for i, v in enumerate(node.input):
                if v == x:
                    node.input[i] = k
        self.outs[k] = list(dims)

    def const(self, data, dtype="f"):
        key = "c" + str(len(self.c))
        self.c.append(NH.from_array(np.asarray(data, dtype), key))
        return key

    def op(self, op, *args, **kwargs):
        key = "t" + str(len(self.nodes))
        self.nodes.append(H.make_node(op, args, [key], name=op + key, **kwargs))
        return key

    def save(self):
        # Drop unused outputs at graph boundaries, including the first ego slice.
        live = set(self.outs)
        nodes = []
        for node in reversed(self.nodes):
            if live.intersection(node.output):
                live.update(node.input)
                nodes.append(node)
        self.nodes = nodes[::-1]
        self.c = [v for v in self.c if v.name in live]
        self.ins = {k: v for k, v in self.ins.items() if k in live}
        graph = H.make_graph(
            self.nodes, self.name, [val(*x) for x in self.ins.items()], [val(*x) for x in self.outs.items()], initializer=self.c
        )
        model = H.make_model(graph, opset_imports=[H.make_opsetid("", 17)], ir_version=9)
        onnx.checker.check_model(model)
        onnx.save(model, "models/" + self.name + ".onnx")

    def rs(self, x, *shape):
        return self.op("Reshape", x, self.const(shape, "int64"))

    def tr(self, x, *perm):
        return self.op("Transpose", x, perm=perm)

    def cat(self, *x):
        return self.op("Concat", *x, axis=1)

    def add(self, x, y):
        return self.op("Add", x, y)

    def mul(self, x, y):
        return self.op("Mul", x, y)

    def relu(self, x):
        return self.op("Relu", x)

    def sl(self, x, a, b, axis=1):
        return self.op("Slice", x, *[self.const([v], "int64") for v in (a, b, axis)])

    def mm(self, x, w, b=None):
        y = self.op("MatMul", x, self.const(w.T))
        return y if b is None else self.add(y, self.const(b))

    def fc(self, x, k, bias=True):
        return self.mm(x, S[k + ".weight"], S[k + ".bias"] if bias else None)

    def norm(self, x, k):
        return self.op("LayerNormalization", x, self.const(S[k + ".weight"]), self.const(S[k + ".bias"]), axis=-1, epsilon=1e-5)

    def mlp(self, x, k, n=2):
        for i in range(n):
            x = self.norm(self.relu(self.fc(x, k + "." + str(3 * i))), k + "." + str(3 * i + 2))
        return x

    def enc(self, a, det=True):
        if not det:
            return self.mlp(a, M + "anchor_encoder.pos_fc")
        return self.cat(
            *(
                self.mlp(self.sl(a, i, j), D + "anchor_encoder." + k + "_fc", 4)
                for i, j, k in [(0, 3, "pos"), (3, 6, "size"), (6, 8, "yaw"), (8, 11, "vel")]
            )
        )

    def attention(self, i, x, pos, n, key, kpos, m, decouple, cold=False, mask=None):
        if mask is not None and n > 80:
            # Four history keys per query. Keep queue softmax below 128 rows.
            return self.op(
                "Concat",
                *[
                    self.attention(
                        i,
                        self.sl(x, b, e, 0),
                        self.sl(pos, b, e, 0),
                        e - b,
                        self.sl(key, 4 * b, 4 * e, 0),
                        self.sl(kpos, 4 * b, 4 * e, 0),
                        4,
                        True,
                        mask=self.sl(mask, b, e, 0),
                    )
                    for b in range(0, n, 80)
                    for e in [min(n, b + 80)]
                ],
                axis=0,
            )

        prefix = self.pre + "layers." + str(i) + ".attn."
        dim = 512 if decouple else 256
        join = self.cat if decouple else self.add
        q = join(x, pos)
        k = q if key == x and pos == kpos else join(key, kpos)
        v = (k if cold else self.fc(key, self.pre + "fc_before", False)) if decouple else key
        y = []
        for u, w, b in zip((q, k, v), np.split(S[prefix + "in_proj_weight"], 3), np.split(S[prefix + "in_proj_bias"], 3)):
            y.append(self.mm(u, w, b))
        d = dim // 8
        if mask is not None:
            qh = self.rs(y[0], n, 1, 8 * d)
            kh = self.rs(y[1], n, 4, 8 * d)
            z = self.rs(self.mul(qh, kh), n * 4, 8, d)
            logits = self.op("ReduceSum", z, self.const([2], "int64"), keepdims=0)
            logits = self.mul(self.rs(logits, n, 4, 8), self.const([d**-0.5]))
            att = self.op("Softmax", self.add(logits, self.rs(mask, n, 4, 1)), axis=1)
            weighted = self.mul(self.rs(att, n * 4, 8, 1), self.rs(y[2], n * 4, 8, d))
            out = self.op("ReduceSum", self.rs(weighted, n, 4, dim), self.const([1], "int64"), keepdims=0)
        else:
            qh = self.tr(self.rs(y[0], n, 8, d), 1, 0, 2)
            kh = self.tr(self.rs(y[1], m, 8, d), 1, 2, 0)
            vh = self.tr(self.rs(y[2], m, 8, d), 1, 0, 2)

            def attend(query):
                scores = self.op("MatMul", self.mul(query, self.const([d**-0.5])), kh)
                return self.op("MatMul", self.op("Softmax", scores, axis=-1), vh)

            if self.pre == D:
                heads = self.op("Concat", *[attend(self.sl(qh, b, min(b + 160, n), 1)) for b in range(0, n, 160)], axis=1)
            else:
                heads = attend(qh)
            out = self.rs(self.tr(heads, 1, 0, 2), n, dim)
        out = self.add(self.fc(out, prefix + "out_proj"), q if decouple else x)
        return self.fc(out, self.pre + "fc_after", False) if decouple else out

    def ffn(self, x, i):
        k = self.pre + f"layers.{i}."
        x = self.norm(x, k + "pre_norm")
        y = self.fc(self.relu(self.fc(x, k + "layers.0.0")), k + "layers.1")
        return self.norm(self.add(y, self.fc(x, k + "identity_fc")), self.pre + f"layers.{i + 1}")

    def perception(self, isdet, idx, post, cold):
        n, a, k, p, c = (900, 11, 600, 13, 10) if isdet else (100, 40, 33, 300, 3)
        if post and isdet and idx >= 3:
            n = 450
        j = idx * 7 + (0 if isdet else 2)
        path = self.pre + f"layers.{j}."
        x = self.arg("x", n, 256)
        if post:
            emb = self.arg("emb", n, 256)
            agg = self.arg("agg", n, 256)
            x = self.ffn(self.cat(self.fc(agg, path + "output_proj"), x), j + 1)
            h = self.add(x, emb)
            r = self.pre + f"layers.{j + 3}."
            y = h
            for t in [0, 5]:
                y = self.norm(self.relu(self.fc(self.relu(self.fc(y, r + f"layers.{t}")), r + f"layers.{t + 2}")), r + f"layers.{t + 4}")
            y = self.mul(self.fc(y, r + "layers.10"), self.const(S[r + "layers.11.scale"]))
            self.out("delta", y, n, a)
            if idx in (0, 5):
                self.out("cls", self.fc(self.mlp(x, r + "cls_layers"), r + "cls_layers.6"), n, c)
            if isdet and idx == 5:
                self.out("quality", self.fc(self.mlp(h, r + "quality_layers"), r + "quality_layers.6"), n, 2)
            self.out("newx", x, n, 256)
            return
        emb = self.enc(self.arg("a", n, a), isdet)
        if idx:
            if cold:
                x = self.attention(j - 3, x, emb, n, x, emb, n, isdet, True)
            else:
                temp = self.arg("temp", k, 256)
                tp = self.enc(self.arg("prior", k, a), isdet) if idx == 1 else self.sl(emb, 0, k, 0)
                x = self.attention(j - 3, x, emb, n, temp, tp, k, isdet)
        if j:
            x = self.attention(j - 2, x, emb, n, x, emb, n, isdet)
            x = self.norm(x, self.pre + f"layers.{j - 1}")
        camera = self.mlp(self.arg("proj", 6, 12), path + "camera_encoder")
        # Split the affine expression W(x+e+camera)+b. No sixfold GEMM.
        t = self.fc(self.add(x, emb), path + "weights_fc")
        z = self.fc(camera, path + "weights_fc", False)
        self.out("row", t, n, 32 * p)
        self.out("cam", z, 6, 32 * p)
        l = 18 if isdet else 600
        self.out("offset", self.fc(x, path + "kps_generator.learnable_fc"), n, l)
        if j:
            self.out("query", x, n, 256)
        self.out("pos", emb, n, 256)

    def split_detection(self, i, side):
        # Both 450-query halves read all 600 history or 900 self keys.
        j = i * 7
        n = 450
        if side is None:
            emb = self.enc(self.arg("a", n, 11))
            x = self.arg("x", n, 256)
            tp = self.enc(self.arg("prior", 600, 11))
            y = self.attention(j - 3, x, emb, n, self.arg("temp", 600, 256), tp, 600, True)
            self.out("pos", self.rs(emb, n // 2, 512), n // 2, 512)
            self.out("mid", y, n, 256)
            return
        mid = [self.arg(f"mid{t}", n, 256) for t in range(2)]
        pp = [self.arg(f"pos{t}", n, 256) for t in range(2)]
        y = self.attention(j - 2, mid[side], pp[side], n, self.op("Concat", *mid, axis=0), self.op("Concat", *pp, axis=0), 900, True)
        y = self.norm(y, D + f"layers.{j - 1}")
        path = D + f"layers.{j}."
        t = self.fc(self.add(y, pp[side]), path + "weights_fc")
        if side == 0:
            cam = self.mlp(self.arg("proj", 6, 12), path + "camera_encoder")
            self.out("cam", self.fc(cam, path + "weights_fc", False), 6, 416)
        self.out("row", t, n, 416)
        self.out("offset", self.fc(y, path + "kps_generator.learnable_fc"), n, 18)
        self.out("query", y, n, 256)

    def joint(self, n):
        x = self.arg("x", n, 256)
        pos = self.enc(self.arg("a", n, 11))
        temp = self.arg("temp", n * 4, 256)
        tp = self.enc(self.arg("ta", n * 4, 11))
        mask = self.arg("mask", n, 4)
        det = self.arg("det", 51, 256)
        dp = self.enc(self.arg("da", 51, 11))
        lines = self.arg("lines", 10, 256)
        lp = self.enc(self.arg("la", 10, 40), False)
        for i in (0, 7, 14):
            x = self.attention(i, x, pos, n, temp, tp, 4, True, mask=mask)
            x = self.attention(i + 1, x, pos, n, det, dp, 51, True)
            x = self.norm(x, J + f"layers.{i + 2}")
            x = self.attention(i + 3, x, pos, n, lines, lp, 10, False)
            x = self.norm(x, J + f"layers.{i + 4}")
            x = self.ffn(x, i + 5)
        self.out("combined", self.add(x, pos), n, 256)
        self.out("ego", self.sl(x, n - 1, n, 0), 1, 256)

    def compact_motion(self):
        chunks = []
        for begin, end in ((0, 80), (80, 151)):
            self.part = (begin, end)
            self.collected = {}
            self.joint(end - begin)
            chunks.append(self.collected["combined"])
        self.part = None
        self.out("combined", self.op("Concat", *chunks, axis=0), 151, 256)
        self.out("ego", self.collected["ego"], 1, 256)
        del self.outs["combined"]
        self.trajectory(150, "combined")

    def trajectory(self, rows=900, x=None):
        if x is None:
            x = self.arg("x", rows + 1, 256)
        motion = self.fc(self.mlp(self.arg("modes", rows * 6, 256), J + "motion_anchor_encoder", 1), J + "motion_anchor_encoder.3")
        plan = self.fc(self.mlp(self.arg("plans", 18, 256), J + "plan_anchor_encoder", 1), J + "plan_anchor_encoder.3")
        ego = self.sl(x, rows, rows + 1, 0)
        mq = self.rs(self.add(self.rs(motion, rows, 6, 256), self.rs(self.sl(x, 0, rows, 0), rows, 1, 256)), rows * 6, 256)
        pq = self.add(plan, ego)
        for q, k, r, c in [(mq, "motion", rows * 6, 24), (pq, "plan", 18, 12)]:
            path = J + "layers.21." + k + "_"
            self.out(k + "cls", self.fc(self.mlp(q, path + "cls_branch"), path + "cls_branch.6"), r, 1)
            y = self.relu(self.fc(q, path + "reg_branch.0"))
            self.out(k + "reg", self.fc(self.relu(self.fc(y, path + "reg_branch.2")), path + "reg_branch.4"), r, c)
        path = J + "layers.21.plan_status_branch."
        y = self.relu(self.fc(ego, path + "0"))
        self.out("status", self.fc(self.relu(self.fc(y, path + "2")), path + "4"), 1, 10)

    def ego(self):
        x = self.tr(self.rs(self.arg("front", 176, 256), 1, 8, 22, 256), 0, 3, 1, 2)
        prefix = J + "instance_queue.ego_feature_encoder."
        for i in (0, 2):
            bn = prefix + str(i + 1) + "."
            scale = S[bn + "weight"] / np.sqrt(S[bn + "running_var"] + 1.0e-5)
            w = S[prefix + str(i) + ".weight"] * scale[:, None, None, None]
            b = S[bn + "bias"] - S[bn + "running_mean"] * scale
            x = self.op("Conv", x, self.const(w), self.const(b), kernel_shape=[3, 3], pads=[1] * 4, strides=[1 if i == 0 else 2] * 2)
        x = self.op("GlobalAveragePool", self.relu(x))
        self.out("ego", self.rs(x, 1, 256), 1, 256)


def export(stock):
    if stock:
        # a = recurrent projection, c = reset projection, b = refinement.
        for key, prefix in [("d", D), ("m", M)]:
            for stage in range(6):
                for suffix in ("a", "b", "c"):
                    if (stage == 0 and suffix == "c") or (key == "d" and stage >= 3 and suffix == "a"):
                        continue
                    graph = Graph(f"{key}{stage}{suffix}", prefix)
                    graph.perception(key == "d", stage, suffix == "b", suffix == "c")
                    graph.save()
        for stage in range(3, 6):
            for label, side in [("temporal", None), ("self0", 0), ("self1", 1)]:
                graph = Graph(f"d{stage}_{label}", D)
                graph.split_detection(stage, side)
                graph.save()
    for name in ("trajectory", "ego", "history", "motion"):
        graph = Graph(name, J)
        if name == "history":
            graph.joint(451)
        elif name == "motion":
            graph.compact_motion()
        elif name == "trajectory":
            graph.trajectory()
        else:
            graph.ego()
        graph.save()
    with open("models/static.bin", "wb") as out:
        for key in (D, M):
            for v in ("instance_feature", "anchor"):
                S[key + "instance_bank." + v].astype("f").tofile(out)
        for v in ("instance_queue.ego_anchor", "motion_anchor", "plan_anchor"):
            S[J + v].astype("f").tofile(out)
        for i in range(6):
            S[D + f"layers.{i * 7}.kps_generator.fix_scale"].astype("f").tofile(out)


if __name__ == "__main__":
    export(sys.argv[1] == "stock")
