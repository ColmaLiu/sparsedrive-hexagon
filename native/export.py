"""Record the port's resident buffers and FastRPC requests without opening a device."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import struct

import numpy as np
import torch

from tilelang.hexagon.runtime import session as rt
from sparsedrive.device import Heads
from sparsedrive.frames import load_frame
from sparsedrive.image import quant_range
from sparsedrive.image_packed import PackedEncoder, packed_kernels


class Recorder(rt.Session):
    """Keep Session's validation and encoding. Substitute files for its socket."""

    def __init__(self, stage, lowered, dual):
        self._closed = False
        self._allocations = {}
        self._buffer_generations = {}
        self._domains = (3, 4) if dual else (3,)
        self.processes = len(self._domains)
        self._multiple_domains = dual
        self.kernels = [rt.SessionKernel(self, i, name, params, outputs) for i, (name, _, params, outputs) in enumerate(lowered)]
        self._sock = self
        self.stage = stage
        self.init = (stage / "init.bin").open("wb")
        self.batch = None

    @contextmanager
    def _exchange(self, timeout=None):
        self.op = None
        yield

    def sendall(self, payload):
        if self.op is None:
            self.op = payload[0]
        if self.op == rt._OP_BATCH:
            self.batch.write(payload)
        elif self.op in (rt._OP_ALLOC, rt._OP_WRITE):
            self.init.write(payload)
        else:
            raise ValueError(f"Unexpected setup operation {self.op}")

    def _recv(self, n):
        # The agent allocates consecutive IDs and checks the real replies on ARM.
        if self.op == rt._OP_ALLOC:
            return struct.pack("<i", len(self._allocations))
        return bytes(n)

    def close(self):
        self.init.close()
        self._closed = True

    def record(self, index, items, control=None):
        with (self.stage / f"batch{index}.bin").open("wb") as self.batch:
            self.pipeline_batch(items, call_limit_ms=40, control=control)
        self.batch = None

    def pipeline(self, ops, steps):
        # Binding prepares the fixed detection queries once.
        if steps != 1 or (self.stage / "batch3.bin").exists():
            raise ValueError("Expected one initialization pipeline")
        self.record(3, [ops])
        return rt.PipelineResult(1, False)

    def last_run_seconds(self):
        return 0.0


def write_frames(folder, stage, count):
    inputs = stage / "inputs"
    inputs.mkdir()
    tokens = []
    for i in range(count):
        path = folder / f"{i:03}.npz"
        with np.load(path, allow_pickle=False) as archive:
            tokens.append(str(archive["input.token"].item()))
        frame = load_frame(path)
        meta = frame["img_metas"][0]
        projection = frame["projection_mat"].reshape(6, 4, 4)
        if not np.all(projection[:, 3] == [0, 0, 0, 1]):
            raise ValueError("Unexpected homogeneous projection row")
        image = frame["img"]
        if image.shape != (1, 6, 3, 256, 704) or image.dtype != np.float32:
            raise ValueError("Expected six normalized FP32 camera views")
        with (inputs / f"frame{i:03}.bin").open("wb") as f:
            for arr in (frame["timestamp"], meta["T_global"], meta["T_global_inv"]):
                np.asarray(arr, dtype="<f8").tofile(f)
            for arr in (projection[:, :3], frame["gt_ego_fut_cmd"], 0):
                np.asarray(arr, dtype="<f4").tofile(f)
            if f.tell() != 568:
                raise ValueError("Unexpected metadata size")
            np.ascontiguousarray(image.transpose(0, 1, 3, 4, 2)).tofile(f)
    (inputs / "tokens").write_text("".join(f"{token}\n" for token in tokens))


def project(out, lowered, views, buffers):
    plans = [(name, src, rt.fastrpc._plan(params, [])) for name, src, params, _ in lowered]
    root = out / "project"
    _, iface = rt.write_project(str(root), plans)
    for header in ("io.h", "client.h"):
        shutil.copyfile(Path(__file__).with_name(header), root / header)
    with (root / "layout.h").open("w") as f:
        print(f"#define SD_BUFFERS {buffers}", file=f)
        for key, buf in views.items():
            print(f"static const struct sd_view sd_{key} = {{{buf.id}, {buf.offset}, {buf.nbytes}}};", file=f)

    # Compile the local loop into the generated agent to reuse its resource
    # handling, validation and dispatch. Fail if the pinned interface changes.
    agent = root / f"{iface}_agent.c"
    text = agent.read_text()
    read = "static int read_full(int fd, void* buf, size_t n) {"
    write = "static int write_full(int fd, const void* buf, size_t n) {"
    main = "int main(int argc, char** argv) {"
    for old, new in (
        (read, '#include "io.h"\n' + read + "\n  if (fd == SD_LOCAL) return sd_read(buf, n);"),
        (write, write + "\n  if (fd == SD_LOCAL) return sd_write(buf, n);"),
        (main, '#include "client.h"\n' + main),
        ("result = serve_session(port, connect_timeout_ms);", "result = sd_run();"),
    ):
        if text.count(old) != 1:
            raise RuntimeError("Incompatible Session agent. Check TILELANG_COMMIT.")
        text = text.replace(old, new)
    agent.write_text(text)
    cmake = root / "CMakeLists.txt"
    cmake.write_text("set_property(GLOBAL PROPERTY JOB_POOLS serial=1)\nset(CMAKE_JOB_POOL_COMPILE serial)\n" + cmake.read_text())
    (out / "interface").write_text(iface)


def export(data, out, count):
    arch = os.environ["HEXAGON_DSP_ARCH"]
    if arch not in ("v73", "v79"):
        raise ValueError("Set HEXAGON_DSP_ARCH to v73 or v79")
    dual = arch == "v73"
    stage = out / "stage"
    stage.mkdir(parents=True)
    weights = torch.load(data / "prepared.pth", mmap=True, weights_only=True, map_location="cpu")["tilelang_weights"]
    folder = data / "encoder"
    ranges = json.loads((folder / "byte_ranges.json").read_text())
    quant = np.array([quant_range(*ranges[f"p{i}"]) for i in range(2, 6)], "f").T.copy()
    heads = Heads(weights, 4 if dual else 6, quantization=quant)
    image = packed_kernels()
    lowered = rt.lower_kernels(image + heads.program.lower())
    with Recorder(stage, lowered, dual) as session:
        encoder = PackedEncoder(session, folder, ranges, dual=dual)
        heads.bind(session, index=len(image), encoder=encoder)
        views = dict(rgb=encoder.rgb, pose=heads.ex.bind(heads.program.pose), camera=heads.ex.bind(heads.program.camera))
        views.update({key: heads.ex.bind(x) for key, x in heads.graphs["decoded"][0].results.items()})
        for i in range(3):
            # Cold start, then each direction of the old/new state swap.
            heads.prev = (1.0, np.eye(4)) if i else None
            names, items = zip(*heads.items())
            print(f"Batch {i}", *names)
            session.record(i, items, heads.control)
            heads.ex.advance()
        project(out, lowered, views, len(session._allocations))
    write_frames(data / "frames", stage, count)
    (out / "arch").write_text(arch)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=81)
    args = parser.parse_args()
    if not 1 <= args.frames <= 81:
        parser.error("Expected 1 to 81 frames")
    torch.set_num_threads(1)
    export(args.data, args.out.resolve(), args.frames)
