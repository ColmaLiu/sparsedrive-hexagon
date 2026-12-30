"""The post-encoder stages of the common batch-one runner."""

from contextlib import contextmanager
import json
from pathlib import Path

import numpy as np
import torch

from tilelang.hexagon.runtime.env import current_environment

from .common import attention_math
from .decode import Decoding, unpack
from .detection_prep import DetectionPrep
from .detection_split import DetectionSplit, check_packets
from .motion import Motion
from .transfers import Transfers
from .runner import Runner, check_metadata
from .perception import Perception
from .prepare import validate
from .resident import Program, Executor, Tensor, metadata


class Heads:
    """Plan both first-frame and recurrent graphs before opening a Session."""

    transfers = None
    prep = None
    split = None

    def __init__(
        self,
        weights,
        workers,
        *,
        quantization=None,
        intermediates=False,
        compact_motion=False,
        map_rows=100,
        history_keys=600,
        detection_rows=900,
        cut=448,
        first_shared=None,
    ):
        validate(weights)
        if map_rows not in (100, 80, 64):
            raise ValueError("Expected 100, 80 or 64 map lines")
        if history_keys not in (384, 600):
            raise ValueError("Expected 384 or 600 detection history keys")
        if detection_rows not in (900, 600):
            raise ValueError("Expected 900 or 600 detection rows")
        if detection_rows == 600:
            if history_keys != 384 or cut not in (256, 288, 320):
                raise ValueError("600 detections require 384 history keys and a cut of 256, 288 or 320")
            if intermediates:
                raise ValueError("The 600-row cut reuses intermediate outputs for the row mapping")
        if (history_keys == 384 or map_rows != 100 or cut != 448 or first_shared is not None) and (
            not compact_motion or quantization is None or current_environment().get("HEXAGON_DSP_ARCH") != "v73"
        ):
            raise ValueError("Reduced heads and detection stripes require the dual byte board path")
        p = self.program = Program(weights, workers, quantization=quantization)
        self.graphs = {
            name: [
                Perception(p).build(
                    name, warm, intermediates=intermediates, map_rows=map_rows, history_keys=history_keys, detection_rows=detection_rows
                )
                for warm in (False, True)
            ]
            for name in ("det", "map")
        }
        self.graphs.update(
            joint=[Motion(p).reserve_compact() if detection_rows == 600 else Motion(p).build()],
            decoded=[Decoding(p).build(paired=compact_motion)],
        )

        # The row split uses the same weights, kernels and result offsets.
        self.pre_motion = ()
        prepared = None
        if compact_motion:
            if workers != 4 or intermediates:
                raise ValueError("Selected motion needs the dual decoded path")
            self.pre_motion, prepared = Motion.prepare_pair(p)
            self.transfers = Transfers(p, prepared[0], self.graphs["decoded"][0].results)
        self.joint_parts = [Motion(p).build(a, b, prepared=prepared) for a, b in ((0, 448), (448, 901))] if workers == 4 else []

        if p.quant and workers == 4 and current_environment().get("HEXAGON_DSP_ARCH") == "v73":
            # From the first shared sampler onward, both lanes need camera rows.
            local_layers = 2 if first_shared == (4, "sample") else 3
            self.prep = DetectionPrep(self.graphs["det"], split=compact_motion, local_layers=local_layers)
            if compact_motion:
                self.split = DetectionSplit(self.prep.rounds[1][0], self.transfers.mask, cut=cut, first_shared=first_shared)

    def bind(self, session, *, index=0, encoder=None):
        p = self.program
        self.dual = tuple(session.domains) == (3, 4)
        if len(session.domains) != 1 and not (self.dual and p.workers == 4):
            raise ValueError("Expected one process or both board cDSPs with four workers each")
        if not self.dual and p.exports["det.instance_feature"].rows == 600:
            raise ValueError("600-row motion requires both board domains")
        self.encoder = encoder
        self.control = None
        image = None
        if encoder is not None:
            if encoder.session is not session or encoder.dual != self.dual:
                raise ValueError("Expected a packed encoder on the same processes")
            image = encoder.arena
            quant = p.constants["pyramid_quantization"][1] if p.quant else None
            if image.nbytes != p.image.size or not np.array_equal(encoder.quantization, quant):
                raise ValueError("Image and heads must agree on the pyramid format and scales")
            if self.dual and not self.transfers:
                self.control = session.buffer(session.control_bytes(max(map(len, self.image_groups()))))
        graphs = sum(self.graphs.values(), [])
        if self.dual:
            graphs.extend(self.joint_parts)
            graphs.extend(self.pre_motion)
        self.ex = Executor(p, graphs, session, kernel_start=index, image=image)
        if self.dual:
            peer = self.graphs["map"] + self.graphs["decoded"] + [self.joint_parts[1], *self.pre_motion[1:]]
            if self.split:
                peer.append(self.graphs["det"][1])
                self.split.bind(self.ex)
            self.peer_workspace = session.buffer(max(g.work_size for g in peer), processes=[1])
        if self.transfers:
            self.transfers.bind(self.ex, encoder)
        if self.dual and self.prep:
            self.prep.bind(self.ex)
        self.reset()
        return self

    def reset(self):
        self.prev = None
        self.length = 0
        self.rollback()

    def begin(self):
        self.times = {}
        self.device_ms = None
        self.pending = None

    def rollback(self):
        self.pending = None

    def commit(self):
        self.ex.advance()
        if self.prep and self.dual:
            self.prep.advance(self.ex)
        if self.transfers:
            self.transfers.advance()
        self.prev = self.pending
        self.length = min(self.length + 1, 4)
        self.pending = None

    def encode(self, images):
        if self.encoder is None:
            raise ValueError("Provide the shared pyramid or attach the image stage")
        self.encoder.write_images(images)
        return self.encoder.arena

    def pack(self, image):
        if self.encoder is not None:
            if image is not self.encoder.arena:
                raise ValueError("Supply normalized images when the encoder is attached")
        else:
            if (
                not isinstance(image, np.ndarray)
                or image.dtype != np.dtype(self.program.image.dtype)
                or image.shape != (89760, 256)
                or not image.flags.c_contiguous
            ):
                raise ValueError("Expected the configured packed feature dtype and shape")
            self.ex.bind(self.program.image).write(image)
        return self.program.image

    def graph(self, name):
        return self.graphs[name][-1 if self.prev else 0]

    def calls(self, graph, process):
        def bind(x):
            if process and isinstance(x, Tensor) and x.pool == "work":
                return self.peer_workspace.at(x.offset, x.size)
            if process and self.transfers and isinstance(x, Tensor):
                return self.transfers.peer(x)
            return self.ex.bind(x)

        return [(self.ex.kernels[key], process, tuple(map(bind, args))) for _, key, args in graph.calls]

    def groups(self, name):
        graph = self.graph(name)
        calls = self.calls(graph, int(self.dual and name == "map"))
        start = 0
        for end in graph.ends:
            yield calls[start:end]
            start = end

    def image_groups(self):
        cameras = range(3 if self.dual else 6)
        # The third view finishes all three pyramids in this group.
        yield [op for camera in cameras for _, op in self.encoder.stages(camera)]

    def paired_rounds(self, name):
        groups = self.groups(name)
        for first, second in zip(groups, groups, strict=True):
            yield first + second

    def tripled_rounds(self, name):
        groups = self.groups(name)
        for first, second, third in zip(groups, groups, groups, strict=True):
            yield first + second + third

    def joint_decoded(self):
        return [op for name in ("joint", "decoded") for group in self.groups(name) for op in group]

    def dual_rounds(self):
        if not self.prep:
            for pair, (left, right) in enumerate(zip(self.paired_rounds("det"), self.paired_rounds("map"), strict=True)):
                yield left, right, pair == 2
            return

        # The first pair hands off the previous anchors and camera projections.
        # Keep the next RPC boundary for the call budget. Each caller can
        # continue immediately, until both sets of final results are needed.
        det, peer = self.prep.rounds[-1 if self.prev else 0]
        left = self.calls(det, 0)
        a, b, _ = det.ends
        first, last = self.tripled_rounds("map")
        yield left[:a], self.calls(peer, 1), True
        yield left[a:b], first, False
        yield left[b:], last, True

    def items(self):
        """Both cDSPs see the same input and own disjoint output lines."""
        session = self.ex.session
        phone = not self.dual and self.program.workers == 6 and current_environment().get("HEXAGON_DSP_ARCH") == "v79"
        if phone and self.encoder is not None and self.program.quant:
            # Joining the two middle triples exceeds 40 ms with two visible cameras per point.
            (image,) = self.image_groups()
            # Move one refinement off the image call to leave headroom there too.
            early_det, middle_det, late_det = self.paired_rounds("det")
            early_map, late_map = self.tripled_rounds("map")
            yield "image_det", image + early_det
            yield "det", middle_det + late_det
            yield "map", early_map
            yield "map_joint_decoded", late_map + self.joint_decoded()
            return

        if self.encoder is not None:
            for group in self.image_groups():
                if self.transfers:
                    left, right = (list(ops) for ops in zip(*group, strict=True))
                    left.append(self.transfers.ingress(0))
                    right.append(self.transfers.ingress(1))
                    # Only recurrent frames use the bounded two-list prefix.
                    prefix = session.ListGroup(2, work_ms=16, timeout_ms=12) if self.split and self.prev else None
                    group = session.Independent(left, right, group=prefix)
                yield "image", group
        if not self.dual:
            rounds = self.tripled_rounds if phone else self.paired_rounds
            for name in ("det", "map"):
                for group in rounds(name):
                    yield name, group
            yield "joint_decoded", self.joint_decoded()
            return

        if self.split and self.prev:
            for i, (left, right, join) in enumerate(self.split.rounds(self)):
                # After map finishes, both lanes run the remaining detection
                # stripes, motion and decode with barriers at the exchanges.
                group = session.ListGroup(len(self.split.pairs) + 1, work_ms=16, timeout_ms=12) if i == 2 else None
                yield "perception", session.Independent(left, right, join=join, group=group)
        else:
            prepare = getattr(self, "pre_motion", ())
            for pair, (left, right, join) in enumerate(self.dual_rounds()):
                if pair == 2 and prepare:
                    left.extend(self.calls(prepare[0], 0))
                    right.extend(self.calls(prepare[1], 1))
                    if self.transfers:
                        left.extend(self.transfers.exchange(0, send=True, joint=False))
                        right.extend(self.transfers.exchange(1, send=True, joint=False))
                yield "perception", session.Independent(left, right, join=join)

        if self.transfers:
            bridge = self.transfers
            motion = []
            tail = []
            for lane, graph in enumerate(self.joint_parts):
                motion.append(
                    [
                        *bridge.exchange(lane, send=False, joint=False, split=bool(self.split and self.prev)),
                        *self.calls(graph, lane),
                        *bridge.exchange(lane, send=True, joint=True),
                    ]
                )
                tail.append([*bridge.exchange(lane, send=False, joint=True), bridge.restore(lane)])
            yield "joint", session.Independent(*motion)
            # Rank is ready. Keep the trajectory rows on the first cDSP and
            # decode map lines and planning, including collisions, on the second.
            decoded = self.graph("decoded")
            tail[0].append(self.calls(decoded, 0)[1])
            tail[1].extend(self.calls(decoded, 1)[2:])
            for lane in (0, 1):
                tail[lane].append(bridge.egress(lane))
            yield "decoded", session.Independent(*tail)
            return
        yield "join", session.Publish(self.ex.buffers["outputs"])
        # Row-local motion layers use one private workspace per domain.
        # Publish the new history before the next frame can match IDs.
        left, right = (self.calls(g, rank) for rank, g in enumerate(self.joint_parts))
        yield "joint", session.Independent(left, right)
        yield "publish", session.Publish(self.ex.completed())
        for group in self.groups("decoded"):
            yield "decoded", group[1:] if prepare else group

    def submit(self, steps):
        labels, items = zip(*steps)
        if self.split and self.dual and self.transfers and labels[-1] == "decoded" and labels[0] == "image":
            check_packets(self.ex.kernels, items)
        result = self.ex.session.pipeline_batch(items, call_limit_ms=40, control=self.control)
        self.device_ms = result.board_wall_ns * 1e-6
        for label, ns in zip(labels, result.item_ns, strict=True):
            self.times.setdefault(label, []).append(ns * 1e-6)

    def stage(self, name):
        """Run one downstream stage on fixed inputs for golden comparisons."""
        self.submit((name, group) for group in self.groups(name))
        return self.graph(name).results

    def prepare(self, meta):
        p = self.program
        check_metadata(meta)
        pose, self.pending = metadata(meta, self.prev)
        camera = np.asarray(meta["projection_mat"])
        if camera.dtype != np.float32 or camera.shape != (1, 6, 4, 4):
            raise ValueError("Expected six camera matrices")
        if self.transfers:
            self.transfers.meta.write(pose.tobytes() + camera.tobytes())
            return
        self.ex.bind(p.pose).write(pose)
        self.ex.bind(p.camera).write(np.ascontiguousarray(camera))

    def run_batch(self, packed):
        if packed is not self.program.image:
            raise ValueError("Unexpected image buffer")
        self.submit(self.items())
        stages = {name: self.graph(name).results for name in self.graphs}
        stages["decoded"] = self.unpack(stages["decoded"])
        return stages

    def unpack(self, result):
        if self.transfers:
            raw = self.transfers.readback.read()
            values = {
                k: np.frombuffer(raw, v.dtype, v.rows * v.cols, v.offset - self.transfers.begin).reshape(v.rows, v.cols)
                for k, v in result.items()
            }
        else:
            values = {k: self.ex.read(v) for k, v in result.items()}
        return unpack(values, min(self.length + 1, 4))

    def state(self):
        """Read the pending frame during a check, or the committed frame after the swap."""
        if self.pending is None and self.prev is None:
            return {}
        index = 1 if self.pending is not None else 0
        return {key: self.ex.read(pair[index]) for key, pair in self.program.state.items()}


@contextmanager
def open_runner(
    prepared,
    export,
    *,
    exact=False,
    map_rows=100,
    history_keys=600,
    detection_rows=900,
    cut=448,
    first_shared=None,
    tap6=False,
    c3_accum=False,
):
    """Open a fitted pixel stream. Use exact=True for pre-Q10 board arithmetic."""
    from tilelang.hexagon.runtime.session import Session
    from .image import quant_range
    from .image_packed import PackedEncoder, packed_kernels

    arch = current_environment().get("HEXAGON_DSP_ARCH")
    if arch not in ("v73", "v79"):
        raise ValueError("Expected v73 (SA8650P) or v79 (SM8750)")
    dual = arch == "v73"
    options = dict(processes=2, domains=[3, 4]) if dual else dict(rpc_pm_qos=True)
    weights = torch.load(prepared, map_location="cpu", mmap=True, weights_only=True)["tilelang_weights"]
    ranges = json.loads((Path(export) / "byte_ranges.json").read_text())
    q = np.array([quant_range(*ranges[f"p{i}"]) for i in range(2, 6)], "f").T.copy()
    with attention_math(exact=exact):
        heads = Heads(
            weights,
            4 if dual else 6,
            quantization=q,
            compact_motion=dual,
            map_rows=map_rows,
            history_keys=history_keys,
            detection_rows=detection_rows,
            cut=cut,
            first_shared=first_shared,
        )
        kernels = heads.program.lower()
    image = packed_kernels(tap6=tap6, c3_accum=c3_accum)
    with Session(image + kernels, **options) as session:
        encoder = PackedEncoder(session, export, ranges, dual=dual, frame_input=dual, tap6=tap6, c3_accum=c3_accum)
        yield Runner(heads.bind(session, index=len(image), encoder=encoder))
