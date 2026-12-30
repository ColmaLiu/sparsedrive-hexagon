"""Detection and map refinement schedules for the prepared stage-2 checkpoint."""

from dataclasses import replace

import numpy as np
from tilelang.hexagon.runtime.env import current_environment

from .attention_fused import detection_attention, detection_queries, selected_queries
from .refinement import predict_branch, fused_update, select_lines, select_objects
from .detection_rows import restore_objects
from .dense import dense, feed_forward, tiles, anchor_embedding, camera_projection
from .line_attention import line_attention, compact_attention
from .geometry import detection_projection, embed_rows, point_projection
from .projection import rows_kernel
from .resident import Schedule, Tensor, align
from .sampler import cached_byte_sampler

OPS = ["Norm", "Add", "Refine", "Warp", "Select", "Insert", "Keep", "Ids"]


class Layers(Schedule):
    def row(self, name, y, *inputs, n=None, k=0, rows=None, count=None, start=0):
        args = inputs + (inputs[0],) * (5 - len(inputs))
        self.call((rows_kernel,), 0, y, *args, OPS.index(name), rows or y.rows, y.cols if n is None else n, k, start, count or y.rows)
        return y

    def packed_weight(self, module, name, n):
        key = (module, name, "tiles", n)
        if key in self.p.constants:
            return self.p.constants[key][0]
        return self.p.constant(key, tiles(np.asarray(self.p.params[module][name])[:n]))

    def sampling_logits(self, module, x, *, output=None, camera=None):
        rows, n = (900, 416) if module.startswith("head.det_head.") else (100, 9600)
        if x.cols != 256 or (camera and x.rows != rows):
            raise ValueError("Invalid camera projection")
        y = output or Tensor(x.rows + (6 if camera else 0), n)
        w = self.packed_weight(module, "logits_weight", n)
        b = self.p.weight(module, "logits_bias")
        if camera:
            self.call((camera_projection, x.rows), 3, x, w, b, y, *camera)
        else:
            self.call((dense, 256, n), 3, x, w, b, y, y.rows)
        return y

    def norm(self, module, x, name=""):
        prefix = name + "_" if name else ""
        g = self.p.weight(module, prefix + "gamma")
        b = self.p.weight(module, prefix + "beta")
        if not (g.cols == b.cols == x.cols <= 512 and x.cols % 32 == 0):
            raise ValueError("Invalid affine")
        return self.row("Norm", Tensor(x.rows, x.cols), x, g, b)

    def add(self, x, y):
        return self.row("Add", Tensor(x.rows, x.cols), x, y)

    def ffn_weights(self, module, post, k):
        h = 2 * k
        params = [self.p.weight(module, "norm_" + key) for key in ("gamma", "beta")]
        for branch, n in (("hidden", h), ("output", 256), ("identity", 256)):
            params.extend([self.packed_weight(module, branch + "_weight", n), self.p.weight(module, branch + "_bias")])
        params.extend(self.p.weight(post, key) for key in ("gamma", "beta"))
        return params

    def feed_forward(self, module, post, x, res=None, *, projection=None, first=0, stop=None):
        k = 512 if res else 256
        params = self.ffn_weights(module, post, k)
        out = Tensor(x.rows, 256)
        if res is not None:
            weight = self.packed_weight(projection, "output_weight", 256)
            bias = self.p.weight(projection, "output_bias")
            self.call((feed_forward, k), 0, out, x, res, *params, x.rows, weight, bias)
        else:
            self.call((feed_forward, k), 0, out, x, *params, first, stop or x.rows)
        return out

    def line_weights(self, module=None):
        if module is None:
            prefix = "head.map_head.anchor_encoder.pos_fc."
            modules = [(prefix + str(i), "", prefix + str(i + 2), "") for i in (0, 3)]
        else:
            modules = [(module, f"camera{i}_", module, f"norm{i}_") for i in range(2)]
        weights = []
        params = []
        for name, affine, norm, suffix in modules:
            weights.append(self.packed_weight(name, affine + "weight", 256))
            params.extend(
                (
                    np.asarray(self.p.params[name][affine + "bias"]),
                    np.asarray(self.p.params[norm][suffix + "gamma"]),
                    np.asarray(self.p.params[norm][suffix + "beta"]),
                )
            )
        vec = self.p.constant(("embedding", module), np.stack(params))
        return (*weights, vec)

    def embedding(self, x, module=None):
        out = Tensor(x.rows, 256)
        self.call((embed_rows, x.cols), 0, out, x, *self.line_weights(module), x.rows)
        return out

    def box_weights(self):
        # Motion also uses these four packed weight and affine pairs independently.
        inputs = []
        for branch, n in (("pos", 128), ("size", 32), ("yaw", 32), ("vel", 64)):
            prefix = f"head.det_head.anchor_encoder.{branch}_fc."
            key = ("chain", prefix)
            if key not in self.p.constants:
                panels = []
                affine = []
                for index in range(4):
                    mod = self.p.params[prefix + str(index * 3)]
                    norm = self.p.params[prefix + str(index * 3 + 2)]
                    panels.append(tiles(np.asarray(mod["weight"])[:n, :n]))
                    affine.extend([np.asarray(mod["bias"])[:n], np.asarray(norm["gamma"]), np.asarray(norm["beta"])])
                self.p.constant(key, np.concatenate(panels))
                self.p.constant(("params", prefix), np.stack(affine))
            inputs.extend((self.p.constants[key][0], self.p.constants["params", prefix][0]))
        return inputs

    def encode(self, a, *, output=None):
        if a.cols == 40:
            return self.embedding(a)
        out = output or Tensor(a.rows, 256)
        self.call((anchor_embedding,), 0, out, a, *self.box_weights(), a.rows)
        return out

    def decoupled(self, module, x, pos, key, key_pos, cold, post=None, slots=None):
        m, n = x.rows, key.rows
        if pos.rows != m or n not in (384, 600, 900) or key_pos.rows < n:
            raise ValueError("Invalid decoupled attention")

        def params(name, width=512):
            return (self.packed_weight(module, name + "_weight", width), self.p.weight(module, name + "_bias"))

        mask = slots or self.p.constant(("mask", n), np.where(np.arange(align(n, 64)) < n, 0, -1.0e30).astype("f"))
        out = Tensor(m, 256)
        after = self.packed_weight(module, "after_weight", 256)
        if post is None:
            bias = self.p.weight(module, "after_bias")
        else:
            bias = self.p.constant(
                (module, "merge"),
                np.stack(
                    [
                        np.asarray(self.p.params[module]["after_bias"]),
                        np.asarray(self.p.params[post]["gamma"]),
                        np.asarray(self.p.params[post]["beta"]),
                    ]
                ),
            )
        fn = selected_queries if slots else detection_queries
        self.call(
            (detection_attention, n, post is not None) if m == 900 else (fn, n, post is not None, m),
            0,
            out,
            x,
            pos,
            key,
            key_pos,
            *params("q"),
            *params("k"),
            *params("v"),
            *params("value_pre"),
            *params("output"),
            after,
            bias,
            mask,
            int(cold),
        )
        return out

    def prediction(self, module, name, x, n, depth=1, norm=True):
        key = (module, name, "hidden")
        if key not in self.p.constants:
            weights = []
            params = np.zeros((2 * depth, 3, 256), "f")
            data = self.p.params[module]
            for i in range(2 * depth):
                layer = f"{name}_linear{i}"
                weights.append(tiles(np.asarray(data[layer + "_weight"])))
                params[i, 0] = np.asarray(data[layer + "_bias"])
                if norm and (i + 1) % depth == 0:
                    group = f"{name}_norm{i // depth}"
                    params[i, 1] = np.asarray(data[group + "_gamma"])
                    params[i, 2] = np.asarray(data[group + "_beta"])
            self.p.constant(key, np.concatenate(weights))
            self.p.constant((module, name, "affine"), params)
        last = f"{name}_linear{2 * depth}"
        head = self.packed_weight(module, last + "_weight", 64)
        out = Tensor(x.rows, n)
        self.call(
            (predict_branch, depth, norm),
            0,
            out,
            x,
            self.p.constants[key][0],
            self.p.constants[module, name, "affine"][0],
            head,
            self.p.weight(module, last + "_bias"),
            x.rows,
            n,
        )
        return out


class Perception(Layers):
    def attend(self, module, x, pos, key=None, key_pos=None, *, cold=False, post=None, slots=None):
        if x.rows not in (100, 64):
            return self.decoupled(module, x, pos, key or x, key_pos or pos, cold, post=post, slots=slots)
        data = self.p.params[module]
        parts = ("q", "k", "v", "output")
        if (module, "panels") not in self.p.constants:
            self.p.constant((module, "panels"), np.concatenate([tiles(np.asarray(data[k + "_weight"])) for k in parts]))
            affine = [np.asarray(data[k + "_bias"]) for k in parts]
            if post:
                affine.extend(np.asarray(self.p.params[post][k]) for k in ("gamma", "beta"))
            self.p.constant((module, "bias"), np.stack(affine))
        n = key.rows if key else x.rows
        if slots is None:
            mask = self.p.constant(("line_mask", n), np.where(np.arange(128) < n, 0, -1.0e30).astype("f"))
        else:
            mask = slots
        out = Tensor(x.rows, 256)
        self.call(
            (compact_attention if slots else line_attention, post is not None),
            0,
            out,
            x,
            pos,
            key or x,
            key_pos or pos,
            self.p.constants[module, "panels"][0],
            self.p.constants[module, "bias"][0],
            mask,
            n,
        )
        return out

    def update(self, module, x, res, pos, anchor, branches, ffn, post, projection, *, select=False):
        rows, width = anchor.rows, anchor.cols
        # Pack the encoder's panels and affine vectors once to share the
        # transfer across workers and stay within the session argument limit.
        panels, affine = ("position", width), ("affine", width)
        if panels not in self.p.constants:
            if width == 11:
                args = self.box_weights()
                weights, params = args[::2], args[1::2]
            else:
                *weights, vector = self.line_weights()
                params = [vector]
            arrays = {tensor: a for tensor, a in self.p.constants.values()}
            for key, tensors in ((panels, weights), (affine, params)):
                self.p.constant(key, np.concatenate([arrays[t].ravel() for t in tensors]))
        ffn_bias = (ffn, "update")
        if ffn_bias not in self.p.constants:
            vectors = [(ffn, "output_bias"), (ffn, "identity_bias"), (post, "gamma"), (post, "beta"), (projection, "output_bias")]
            self.p.constant(ffn_bias, np.stack([np.asarray(self.p.params[name][key]) for name, key in vectors]))
        keys = [(module, "boxes", branches, key) for key in ("weights", "parameters", "heads", "bias")]
        if keys[0] not in self.p.constants:
            data = self.p.params[module]
            weights, heads, biases = [], [], []
            params = np.zeros((2 + branches * 2, 3, 256), "f")
            for name, depth in [("regression", 2), ("classification", 1), ("quality", 1)][:branches]:
                for j in range(2 * depth):
                    i = len(weights)
                    prefix = f"{name}_linear{j}_"
                    weights.append(tiles(np.asarray(data[prefix + "weight"])))
                    params[i, 0] = np.asarray(data[prefix + "bias"])
                    if (j + 1) % depth == 0:
                        norm = f"{name}_norm{j // depth}_"
                        params[i, 1] = np.asarray(data[norm + "gamma"])
                        params[i, 2] = np.asarray(data[norm + "beta"])
                prefix = f"{name}_linear{2 * depth}_"
                heads.append(tiles(np.asarray(data[prefix + "weight"])[:64]))
                biases.append(np.asarray(data[prefix + "bias"])[:64])
            for key, value in zip(keys, [np.concatenate(weights), params, np.concatenate(heads), np.stack(biases)]):
                self.p.constant(key, value)
        kept = (600 if width == 11 else 64) if select else rows
        out = Tensor(kept, width)
        cls, quality = Tensor(rows, 10 if width == 11 else 3), Tensor(rows, 2)
        feature, encoded = Tensor(kept, 256), Tensor(kept, 256)
        self.call(
            (select_objects if width == 11 else select_lines,) if select else (fused_update, rows, branches),
            0,
            feature,
            x,
            res,
            self.p.weight(ffn, "norm_gamma"),
            self.p.weight(ffn, "norm_beta"),
            self.packed_weight(ffn, "hidden_weight", 1024),
            self.p.weight(ffn, "hidden_bias"),
            self.packed_weight(ffn, "output_weight", 256),
            self.packed_weight(ffn, "identity_weight", 256),
            self.packed_weight(projection, "output_weight", 256),
            self.p.constants[ffn_bias][0],
            out,
            cls,
            quality,
            pos,
            anchor,
            *(self.p.constants[k][0] for k in keys),
            self.p.weight(module, "regression_scale"),
            self.p.pose,
            encoded,
            self.p.constants[panels][0],
            self.p.constants[affine][0],
        )
        return feature, out, cls, quality, encoded

    def sample(self, points, logits, bias):
        r = points.rows
        aggregate = Tensor(r, 256)
        extra = (self.p.quant,) if self.p.quant else ()
        self.call((self.p.sampler, r), 4, self.p.image, points, logits, self.p.camera, aggregate, bias, *extra)
        return aggregate

    def points(self, module, x, anchor, *, output=None):
        r = x.rows
        p = 13 if r == 900 else 300
        points = output or Tensor(r, p * 3)
        w = self.packed_weight(module, "offset_weight", 64 if p == 13 else 640)
        self.call((point_projection, r), 0, points, x, w, self.p.weight(module, "offset_bias"), anchor, self.p.weight(module, "prior"))
        return points

    def initial_queries(self, x, anchor):
        """Only the camera term of the first detection projection varies by frame."""
        module = "head.det_head.layers.0"
        p = self.p
        pos = self.encode(anchor, output=p.reserve(900, 256, "fixed"))
        points = self.points(module, x, anchor, output=p.reserve(900, 39, "fixed"))
        # The sampler consumes the query rows followed by the six camera rows.
        query = p.reserve(900, 416, "fixed")
        camera = p.reserve(6, 416, "fixed")
        assert camera.offset == query.offset + query.size
        self.sampling_logits(module, self.add(x, pos), output=query)
        logits = Tensor(906, 416, pool="fixed", offset=query.offset)
        self.results = dict(pos=pos, points=points, logits=logits, camera=camera)
        return self.finish()

    def deform(self, module, x, anchor, pos, *, initial=False):
        cam = self.embedding(self.p.camera, module)
        if self.p.quant and self.p.workers == 4 and current_environment().get("HEXAGON_DSP_ARCH") == "v73":
            rows = x.rows
            p, n = (13, 64) if rows in (900, 600) else (300, 640)
            out = Tensor(rows, 256)
            # Four words per visible point. Even all views overlapping fit.
            scratch = Tensor(4, ((rows * p + 31) // 32) * 32 * 4, "i")
            bias = self.p.weight(module, "logits_bias")
            if initial:
                fixed = self.p.initial.results
                self.sampling_logits(module, cam, output=fixed["camera"])
                features = (fixed["points"], fixed["logits"])
                weights = ()
            else:
                features = (x, pos)
                weights = (
                    cam,
                    anchor,
                    self.p.weight(module, "prior"),
                    self.packed_weight(module, "offset_weight", n),
                    self.p.weight(module, "offset_bias"),
                    self.packed_weight(module, "logits_weight", (p + 1) // 2 * 64),
                )
            self.call(
                (cached_byte_sampler, rows, not initial),
                4,
                self.p.image,
                *features,
                self.p.camera,
                out,
                bias,
                self.p.quant,
                scratch,
                *weights,
            )
            return out
        if initial:
            fixed = self.p.initial.results
            points, logits = fixed["points"], fixed["logits"]
            self.sampling_logits(module, cam, output=fixed["camera"])
        elif x.rows == 900:
            # Initial object queries are fixed. Only the five later rounds
            # need both products from the same changing feature rows.
            points = Tensor(900, 39)
            logits = Tensor(906, 416)
            self.call(
                (detection_projection,),
                0,
                points,
                x,
                self.packed_weight(module, "offset_weight", 64),
                self.p.weight(module, "offset_bias"),
                anchor,
                self.p.weight(module, "prior"),
                self.packed_weight(module, "logits_weight", 416),
                self.p.weight(module, "logits_bias"),
                logits,
                pos,
                cam,
            )
        else:
            points = self.points(module, x, anchor)
            logits = self.sampling_logits(module, x, camera=(pos, cam))
        return self.sample(points, logits, self.p.weight(module, "logits_bias"))

    def build(self, name, warm, *, intermediates=True, map_rows=100, history_keys=600, detection_rows=900):
        if name not in ("det", "map"):
            raise ValueError(name)
        det = name == "det"
        n, k, d, classes = (900, 600, 11, 10) if det else (100, 33, 40, 3)
        self.tag = name + ".initial"
        old_feat, new_feat = self.p.history(name + ".feature", k, 256)
        old_anchor, new_anchor = self.p.history(name + ".anchor", k, d)
        old_scores, new_scores = self.p.history(name + ".scores", 1, 2 * k + 1 if det else k)
        pose = self.p.pose
        x = self.p.weight(name, "feature")
        a = self.p.weight(name, "anchor")
        if det and self.p.initial is None:
            self.p.initial = Perception(self.p).initial_queries(x, a)
        pos = self.p.initial.results["pos"] if det else self.encode(a)
        if warm:
            warped = self.row("Warp", Tensor(k, d), old_anchor, pose)
            temp_pos = self.encode(warped)
            # The cache is already ranked on the DSP with decayed scores
            # and stable ties. Only temporal attention reads a shorter view.
            # Insertion, tracking and the next cache still use all 600 rows.
            history = replace(old_feat, rows=history_keys) if det else old_feat
        index = 0

        def layer(op):
            nonlocal index
            self.tag = f"{name}.{index:02}.{op}"
            module = f"head.{name}_head.layers.{index}"
            index += 1
            return module

        slots = None
        for i in range(6):
            if i:
                self.split()
                mod = layer("temp_gnn")
                x = self.attend(mod, x, pos, history, temp_pos, slots=slots) if warm else self.attend(mod, x, pos, cold=True, slots=slots)
            if i or not det:
                if det:
                    x = self.decoupled(layer("gnn"), x, pos, x, pos, False, post=layer("norm"), slots=slots)
                else:
                    x = self.attend(layer("gnn"), x, pos, post=layer("norm"), slots=slots)
            res = x
            projection = layer("deformable")
            x = self.deform(projection, x, a, pos, initial=det and i == 0)
            ffn, post = layer("ffn"), layer("norm")
            # Only the cut needs another intermediate classification.
            select = (det and i == 2 and detection_rows == 600) or (not det and i == 1 and map_rows == 64)
            scored = select or intermediates or i in (0, 5)
            quality_needed = det and (intermediates or i == 5)
            branches = 1 + int(scored) + int(quality_needed)
            x, a, cls, quality, pos = self.update(layer("refine"), x, res, pos, a, branches, ffn, post, projection, select=select)
            if select and det:
                slots = self.results["det.slots"] = quality
            elif select:
                n, slots = map_rows, quality
                # Detection stripes reuse the map workspace before the deferred cache.
                self.results["map.slots"] = slots
            if det and i == 5 and slots is not None:
                # Reconstruct the downstream row addresses once, after the
                # three small layers. Both lanes can do this independently.
                packed = x, a, cls, quality, pos
                x, a, cls, quality, pos = (Tensor(900, t.cols) for t in packed)
                self.tag = "det.restore"
                self.call((restore_objects,), 0, x, a, cls, quality, pos, *packed, slots)
                slots = None
            if intermediates or i == 5:
                self.results[f"{name}.prediction.{i}"] = a
                self.results[f"{name}.classification.{i}"] = cls
                if det:
                    self.results[f"{name}.quality.{i}"] = quality
            if not i and warm:
                rank = self.row("Select", Tensor(1, n - k, "i"), cls, rows=n, n=classes, k=n - k)
                x = self.row("Insert", Tensor(n, 256), x, old_feat, rank, pose, k=k)
                a = self.row("Insert", Tensor(n, d), a, warped, rank, pose, k=k)
                # Encoding is per row. Insert the already encoded history
                # in the same order as its anchors and features.
                pos = self.row("Insert", Tensor(n, 256), pos, temp_pos, rank, pose, k=k)
            if i:
                temp_pos = pos
        self.tag = name + ".cache"
        self.results[name + ".instance_feature"] = x
        self.results[name + ".anchor_embed"] = pos
        rank = self.row("Select", Tensor(1, n + k), cls, old_scores, pose, slots or cls, n=classes, k=k, rows=n, start=2 if slots else 1)
        self.row("Keep", new_feat, x, x, rank)
        self.row("Keep", new_anchor, a, a, rank)
        if det:
            ids = self.row("Ids", Tensor(1, n + 1, "i"), old_scores, pose, rows=n, k=k)
            self.results[name + ".instance_id"] = ids
        self.row("Keep", new_scores, ids if det else cls, cls, rank, n=0, k=k, rows=k, count=k)
        return self.finish()
