"""Four-slot object and ego history, motion modes and command-conditioned paths."""

import numpy as np
from tilelang.hexagon import language as T

from .motion_history import update_queue, prepare_slots, encode_past, attend_history, INDEX, PADDED, BEGIN
from .motion_history import compact_queue, compact_slots, selected_queue, selected_slots, selected_history
from .motion_attention import map_block, small_attention, selected_attention
from .common import q10_attention
from .dense import feed_forward_stage
from .decode import _key_order, rank_motion, compact_rank
from .motion_modes import compact_modes, mode_weights, predict_modes, selected_modes
from .motion_ego import ego_kernel, ego_weights
from .front import front_p5
from .perception import Layers
from .resident import Tensor

JOINT = ["Ego", "Append", "Save", "Last"]


def motion_rows(workers):
    @T.prim_func
    def joint(
        y: T.Tensor((1,), "float32"),
        a: T.Tensor((1,), "float32"),
        b: T.Tensor((1,), "float32"),
        c: T.Tensor((1,), "float32"),
        d: T.Tensor((1,), "float32"),
        e: T.Tensor((1,), "float32"),
        op: T.int32,
        rows: T.int32,
        n: T.int32,
        k: T.int32,
        start: T.int32,
        count: T.int32,
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            dst = T.make_tensor_from_addr(y.data, (rows, n), "float32")
            src = T.make_tensor_from_addr(a.data, (T.max(rows, 901), n), "float32")
            tail = T.make_tensor_from_addr(b.data, (901, n), "float32")
            vectors = T.make_tensor_from_addr(y.data, (rows, 256), "float32")
            features = T.make_tensor_from_addr(a.data, (T.max(rows, 901), 256), "float32")
            current = T.make_tensor_from_addr(b.data, (901, 256), "float32")
            pose = T.make_tensor_from_addr(c.data, (32,), "float32")
            # Keep dispatch inside the worker grid during loop unswitching.
            action = T.alloc_local((1,), "int32")
            width = T.alloc_local((1,), "int32")
            action[0] = op
            width[0] = n
            for i in T.serial(T.ceildiv(count, workers)):
                r = start + workers * i + worker
                if r < start + count:
                    if action[0] == 0:
                        for j in T.serial(11):
                            dst[r, j] = src[0, j]
                        dst[r, 9] = T.if_then_else(pose[18] != 0, tail[0, 6], T.float32(0))
                    elif action[0] == 3:
                        for j in T.Parallel(256):
                            vectors[r, j] = features[900, j]
                    elif r == rows - 1:
                        source = T.if_then_else(action[0] == 2, 900, 0)
                        if width[0] == 256:
                            for j in T.Parallel(256):
                                vectors[r, j] = current[source, j]
                        else:
                            for j in T.serial(n):
                                dst[r, j] = tail[source, j]
                    else:
                        if width[0] == 256:
                            for j in T.Parallel(256):
                                vectors[r, j] = features[r, j]
                        else:
                            for j in T.serial(n):
                                dst[r, j] = src[r, j]

    return joint


def compact_map_keys(workers):
    return motion_keys(workers, map_rows=64)


def retained_map_keys(workers):
    return motion_keys(workers, map_rows=80)


def motion_keys(workers, *, map_rows=100, objects=900):
    """Gather both attention banks while one worker ranks the map lines."""

    @T.prim_func
    def gather(
        det: T.Tensor((51, 256), "float32"),
        dpos: T.Tensor((51, 256), "float32"),
        lines: T.Tensor((10, 256), "float32"),
        lpos: T.Tensor((10, 256), "float32"),
        mask: T.Tensor((PADDED,), "int32"),
        x: T.Tensor((objects, 256), "float32"),
        pos: T.Tensor((objects, 256), "float32"),
        ego: T.Tensor((1, 256), "float32"),
        ego_pos: T.Tensor((1, 256), "float32"),
        scores: T.Tensor((map_rows, 3), "float32"),
        y: T.Tensor((map_rows, 256), "float32"),
        yp: T.Tensor((map_rows, 256), "float32"),
    ):
        with T.Kernel(workers, num_workers=workers) as w:
            if w == 0:
                ids = T.alloc_local((10,), "int32")
                _key_order(ids, scores, map_rows, 3, 10)
                for i in T.serial(10):
                    row = ids[i]
                    for j in T.Parallel(256):
                        lines[i, j] = y[row, j]
                        lpos[i, j] = yp[row, j]
            else:
                # Three workers each write 17 rows, including the ego key.
                for i in T.serial(17):
                    r = (w - 1) * 17 + i
                    if r == 50:
                        for j in T.Parallel(256):
                            det[r, j] = ego[0, j]
                            dpos[r, j] = ego_pos[0, j]
                    else:
                        pair = mask[902 + r // 2]
                        row = T.if_then_else(r % 2 == 0, pair % 65536, pair // 65536)
                        for j in T.Parallel(256):
                            det[r, j] = x[row, j]
                            dpos[r, j] = pos[row, j]

    return gather


def selected_ffn(workers):
    stage = feed_forward_stage(256, workers)

    @T.prim_func
    def block(
        y: T.Tensor((901, 256), "float32"),
        x: T.Tensor((901, 256), "float32"),
        gamma: T.Tensor((256,), "float32"),
        beta: T.Tensor((256,), "float32"),
        hidden: T.Tensor((256 * 512,), "float16"),
        bias: T.Tensor((512,), "float32"),
        output: T.Tensor((512 * 256,), "float16"),
        out_bias: T.Tensor((256,), "float32"),
        identity: T.Tensor((256 * 256,), "float16"),
        id_bias: T.Tensor((256,), "float32"),
        post_g: T.Tensor((256,), "float32"),
        post_b: T.Tensor((256,), "float32"),
        index: T.Tensor((INDEX,), "int32"),
    ):
        with T.Kernel(workers, num_workers=workers) as bx:
            T.annotate_dma_only(hidden, output, identity)
            stage(
                bx, 0, y, x, x, gamma, beta, hidden, bias, output, out_bias, identity, id_bias, post_g, post_b, index[2], identity, id_bias
            )

    return block


def finish_selected(workers, *, objects=900):
    @T.prim_func
    def combine(
        both: T.Tensor((901, 256), "float32"),
        history: T.Tensor((4 * (objects + 1), 256), "float32"),
        x: T.Tensor((901, 256), "float32"),
        pos: T.Tensor((901, 256), "float32"),
        index: T.Tensor((INDEX,), "int32"),
    ):
        with T.Kernel(workers, num_workers=workers) as worker:
            for tile in T.serial(T.ceildiv(index[2], workers)):
                i = tile * workers + worker
                if i < index[2]:
                    row = index[32 + i]
                    for j in T.Parallel(256):
                        both[T.if_then_else(row == objects, 900, row), j] = x[i, j] + pos[i, j]
                    if row == objects:
                        for j in T.Parallel(256):
                            history[4 * objects + 3, j] = x[i, j]
                    else:
                        # Reuse the now dead slot offsets for the mode-to-object lookup.
                        index[BEGIN + i - T.if_then_else(i > index[3], 1, 0)] = row

    return combine


def finish_compact(workers):
    return finish_selected(workers, objects=600)


def compact_keys(map_rows, workers):
    return motion_keys(workers, map_rows=map_rows, objects=600)


class Motion(Layers):
    def reserve_compact(self):
        # Only the paired schedule is used. Reserve its public outputs
        # before placing the contiguous decoded record and routing mask.
        self.p.history("status", 1, 10)
        self.p.history("tracks", 601, 4)
        self.p.history("features", 2404, 256)
        self.p.history("boxes", 2404, 11)
        for i, rows in enumerate((3600, 18)):
            self.results[f"joint.{i}.classification.0"] = Tensor(rows, 1)
            self.results[f"joint.{i}.prediction.0"] = Tensor(rows, 12 if i else 24)
        self.results["joint.1.status.0"] = Tensor(1, 10)
        return self.finish()

    @staticmethod
    def prepare_pair(p):
        """Rank once at the end of detection and hide ego work behind it."""
        det, lines = Motion(p), Motion(p)
        det.tag, lines.tag = "rank", "ego"
        mask = p.reserve(1, PADDED, "outputs", "i")
        t = p.exports
        det.call(
            (compact_rank if t["det.instance_feature"].rows == 600 else rank_motion,),
            0,
            t["rank"],
            mask,
            t["det.classification.5"],
            t["det.quality.5"],
            t["det.instance_id"],
        )
        ego, box = lines.ego(p.state["status"][0])
        pos = lines.encode(box)
        lines.results = {"motion.ego": ego, "motion.box": box, "motion.pos": pos}
        return (det.finish(), lines.finish()), (mask, ego, box, pos)

    def op(self, name, out, *inputs):
        args = inputs + (inputs[0],) * (5 - len(inputs))
        self.call((motion_rows,), 0, out, *args, JOINT.index(name), out.rows, out.cols, 0, 0, out.rows)
        return out

    def ego(self, status):
        x = Tensor(176, 256, "e")
        self.call((front_p5, self.p.quant is not None), 0, x, self.p.image, self.p.quant or self.p.pose)
        params = []
        for i in range(2):
            name = f"ego_conv_{i}"
            data = self.p.params[name]
            params.append(self.p.constant((name, "tiles"), ego_weights(data["weight"])))
            params.append(self.p.constant((name, "float_bias"), np.asarray(data["bias"], "f")))
        out = Tensor(1, 256)
        self.call((ego_kernel,), 0, out, x, *params)
        x = out
        a = self.op("Ego", Tensor(1, 11), self.p.weight("motion_priors", "ego"), status, self.p.pose)
        return x, a

    def append(self, x, ego):
        return self.op("Append", Tensor(x.rows + 1, x.cols), x, ego)

    def selected(self, name, k):
        cls = self.p.exports[name + ".classification.5"]
        order = self.row("Select", Tensor(1, k, "i"), cls, n=cls.cols, rows=cls.rows, k=k)
        return [
            self.row("Keep", Tensor(k, 256), self.p.exports[name + "." + key], cls, order) for key in ("instance_feature", "anchor_embed")
        ]

    def compact(self, x, boxes, pos, prepared):
        p = self.p
        index = Tensor(1, INDEX, "i")
        past = Tensor(3 * p.state["tracks"][0].rows, 11)
        old_tracks, tracks = p.state["tracks"]
        old_hist, new_hist = p.state["features"]
        old_box, history_box = p.state["boxes"]
        args = (tracks, index, new_hist, history_box, past, p.exports["det.classification.5"], p.exports["det.instance_id"], old_tracks)
        if prepared:
            mask, ego, box, ego_pos = prepared
            t = p.exports
            self.call(
                (compact_queue if self.reduced else selected_queue,),
                0,
                *args,
                t["det.instance_feature"],
                t["det.prediction.5"],
                old_hist,
                old_box,
                int(self.first != 0),
                mask,
                x,
                pos,
                t["det.anchor_embed"],
                ego,
                box,
                ego_pos,
                p.pose,
            )
            slot_input = past
        else:
            self.call((update_queue,), 0, *args, x, boxes, old_hist, old_box, self.first, self.stop, p.pose)
            slot_input = Tensor(2703, 256)
            for part, start, d, width, column in (
                ("pos", 0, 3, 128, 0),
                ("size", 3, 3, 32, 128),
                ("yaw", 6, 2, 32, 160),
                ("vel", 8, 3, 64, 192),
            ):
                prefix = f"head.det_head.anchor_encoder.{part}_fc."
                self.call(
                    (encode_past, width),
                    0,
                    slot_input,
                    past,
                    p.constants["chain", prefix][0],
                    p.constants["params", prefix][0],
                    index,
                    start,
                    d,
                    column,
                )
        first = "head.motion_plan_head.layers.0"
        for layer in (7, 14):
            other = f"head.motion_plan_head.layers.{layer}"
            for k in ("value_pre_weight", "value_pre_bias"):
                if not np.array_equal(p.params[first][k], p.params[other][k]):
                    raise ValueError("Expected a shared temporal value projection")
        values = Tensor(PADDED * 4, 512, "e")
        keys = Tensor(PADDED * 4, 512, "e")
        self.call(
            (compact_slots if self.reduced else selected_slots if prepared else prepare_slots,),
            0,
            values,
            keys,
            new_hist,
            pos,
            slot_input,
            index,
            self.packed_weight(first, "value_pre_weight", 512),
            p.weight(first, "value_pre_bias"),
            *(self.box_weights() if prepared else ()),
        )
        return values, keys, index

    def temporal(self, module, x, pos, hist, hpos, stats):
        out = Tensor(901, 256)
        params = []
        for key in ("q", "k", "v", "output", "after"):
            params.extend(
                [self.packed_weight(module, key + "_weight", 256 if key == "after" else 512), self.p.weight(module, key + "_bias")]
            )
        self.call((selected_history if self.order else attend_history,), 0, out, x, pos, hist, hpos, stats, *params)
        return out

    def cross(self, module, norm, x, pos, key, key_pos, ffn=None):
        objects = key.rows == 51
        n = 512 if objects else 256
        out = Tensor(901, 256)
        params = []
        for name in ("q", "k", "v", "output", "value_pre", "after"):
            if not objects and name in ("value_pre", "after"):
                # Map attention has no up/down projection.
                if ffn is None:
                    params.extend(params[:2])
            else:
                params.extend(
                    [self.packed_weight(module, name + "_weight", 256 if name == "after" else n), self.p.weight(module, name + "_bias")]
                )
        params.extend([self.p.weight(norm, "gamma"), self.p.weight(norm, "beta")])
        if ffn is not None:
            self.call((map_block,), 0, x, pos, key, key_pos, *params, *self.ffn_weights(*ffn, 256), self.order)
            return x
        self.call(
            (selected_attention if self.order else small_attention, objects),
            0,
            out,
            x,
            pos,
            key,
            key_pos,
            *params,
            0 if self.order else self.first,
            self.order or self.stop,
        )
        return out

    def trajectories(self, module, name, features, width):
        rows = 18 if name == "plan" else 6 * self.p.exports["det.instance_feature"].rows
        logits = Tensor(rows, 1)
        paths = Tensor(rows, width)
        inv = np.reciprocal(np.asarray(self.p.params["motion_priors"]["wavelength"]).ravel()[::2])
        weights, affine = mode_weights(self.p.params, module, name)
        outputs = []
        for branch in ("cls", "reg"):
            layer = f"{name}_{branch}_linear2"
            outputs.extend([self.packed_weight(module, layer + "_weight", 64), self.p.weight(module, layer + "_bias")])
        packed = self.order if name == "motion" else None
        self.call(
            (compact_modes, bool(packed)) if self.reduced else (selected_modes if packed else predict_modes,),
            0,
            logits,
            paths,
            features,
            self.p.weight("motion_priors", name),
            self.p.constant("inverse_wavelength", inv),
            self.p.exports["det.classification.5"],
            self.p.exports["det.prediction.5"],
            self.p.constant((module, name, "tiles"), weights),
            self.p.constant((module, name, "affine"), affine),
            *outputs,
            0 if name == "plan" or packed else self.first * 6,
            rows if name == "plan" else packed or min(self.stop, 900) * 6,
            width,
        )
        return logits, paths

    def build(self, first=0, stop=901, *, prepared=None):
        # Keep complete 64-row tiles on each cDSP up to the final tail.
        if not (0 <= first < stop <= 901) or first % 64 or (stop != 901 and stop % 64):
            raise ValueError("Invalid motion row interval")
        self.first, self.stop = first, stop
        self.tag = "history"
        t = self.p.exports
        old_status, new_status = self.p.history("status", 1, 10)
        agents = t["det.instance_feature"].rows + 1
        self.reduced = agents == 601
        self.p.history("tracks", agents, 4)
        _, new_hist = self.p.history("features", agents * 4, 256)
        self.p.history("boxes", agents * 4, 11)
        if prepared:
            _, ego, _, ego_pos = prepared
            x, pos, boxes = Tensor(901, 256), Tensor(901, 256), None
        else:
            ego, ego_box = self.ego(old_status)
            ego_pos = self.encode(ego_box)
            x = self.append(t["det.instance_feature"], ego)
            pos = self.append(t["det.anchor_embed"], ego_pos)
            boxes = self.append(t["det.prediction.5"], ego_box)
        hist, hpos, tracks = self.compact(x, boxes, pos, prepared)
        self.order = tracks if prepared else None
        if prepared:
            det_key, det_pos = Tensor(51, 256), Tensor(51, 256)
            map_key, map_pos = Tensor(10, 256), Tensor(10, 256)
            self.call(
                (compact_keys, t["map.classification.5"].rows)
                if self.reduced
                else ({64: compact_map_keys, 80: retained_map_keys, 100: motion_keys}[t["map.classification.5"].rows],),
                0,
                det_key,
                det_pos,
                map_key,
                map_pos,
                prepared[0],
                t["det.instance_feature"],
                t["det.anchor_embed"],
                ego,
                ego_pos,
                t["map.classification.5"],
                t["map.instance_feature"],
                t["map.anchor_embed"],
            )
        else:
            det_key, det_pos = self.selected("det", 50)
            det_key, det_pos = self.append(det_key, ego), self.append(det_pos, ego_pos)
            map_key, map_pos = self.selected("map", 10)
        for i in range(3):
            self.tag = f"motion.{i}"

            def layer(j, index=i):
                return f"head.motion_plan_head.layers.{index * 7 + j}"

            x = self.temporal(layer(0), x, pos, hist, hpos, tracks)
            x = self.cross(layer(1), layer(2), x, pos, det_key, det_pos)
            # Fast math applies to the whole kernel. Keep both feed-forward
            # norms on regular rsqrt even when attention uses fast rsqrt.
            ffn = (layer(5), layer(6)) if prepared and not q10_attention(self.p.workers) else None
            x = self.cross(layer(3), layer(4), x, pos, map_key, map_pos, ffn)
            if prepared and not ffn:
                out = Tensor(901, 256)
                self.call((selected_ffn,), 0, out, x, *self.ffn_weights(layer(5), layer(6), 256), tracks)
                x = out
            elif not prepared:
                x = self.feed_forward(layer(5), layer(6), x, first=first, stop=stop)
        self.split()
        self.tag = "modes"
        # Only the partition with the ego row saves its feature and predicts the plan.
        owns_ego = stop == 901
        if prepared:
            both = Tensor(901, 256)
            self.call((finish_compact if self.reduced else finish_selected,), 0, both, new_hist, x, pos, tracks)
        else:
            if owns_ego:
                self.call((motion_rows,), 0, new_hist, new_hist, x, x, x, x, JOINT.index("Save"), 3604, 256, 0, 3603, 1)
            both = self.row("Add", Tensor(901, 256), x, pos, start=first, count=stop - first)
        mod = "head.motion_plan_head.layers.21"
        for i, name in enumerate(("motion", "plan") if owns_ego else ("motion",)):
            logits, paths = self.trajectories(mod, name, both, 12 if i else 24)
            self.results[f"joint.{i}.classification.0"] = logits
            self.results[f"joint.{i}.prediction.0"] = paths
        if not owns_ego:
            return self.finish()
        status = self.prediction(mod, "plan_status", self.op("Last", Tensor(1, 256), both), 10, norm=False)
        self.op("Append", new_status, status, status)
        self.results["joint.1.status.0"] = status
        return self.finish()
