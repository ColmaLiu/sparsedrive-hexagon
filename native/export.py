"""Export the frame loop and its inputs without opening a device."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from tilelang.hexagon.runtime import package
from tilelang.hexagon.runtime.client import Executable
from sparsedrive.device import open_runner
from sparsedrive.frames import load_frame
from sparsedrive.resident import align


# Each row gives the DSP work budget in ms and the kernel counts
# (left, right) for each pair sharing the call. Matching counts verify
# the launch structure. Measure timing again when changing a boundary.
def board_calls(*, first, exact, first_shared=None, detection_rows=900):
    # Q10 keeps the three feed-forward kernels separate on each lane.
    left, right = (20, 26) if exact else (23, 29)
    compact = int(detection_rows == 600)
    if first:
        return (
            (12, [(13, 13)]),
            (6, [(4, 6)]),
            (22, [(11, 15)]),
            (23, [(20, 25)]),
            (7, [(left, right + 1)]),
            (3, [(9, 11)]),
        )
    # At each join, the producer sends the stripes needed by the
    # following operation. A later boundary leaves more local work.
    prefix, body, transfers = {
        (4, "sample"): ((9, 13), (16, 31), [(3, 6), (3, 3), (5, 5), (3, 3)]),
        (5, "temporal"): ((10, 12), (18, 31), [(2, 5), (5, 5), (3, 3)]),
        (5, "sample"): ((10, 12), (20, 31), [(3, 6), (3, 3)]),
        (6, "temporal"): ((10, 6), (22, 37), [(2, 5)]),
    }[first_shared or (5, "sample")]
    if compact:
        # Send the stable row order once for the remaining history reads.
        body = body[0] + 1, body[1]
        transfers[0] = transfers[0][0], transfers[0][1] + 1
    return (
        (16, [(13, 13), prefix]),
        (28, [body]),
        (16, [*transfers, (8, 9), (12, 14), (left, right), (9, 11)]),
    )


def check_board_calls(pairs, plan):
    """Check DSP work and total peer wait separately from the 40 ms ARM guard."""
    start = 0
    for work_ms, counts in plan:
        if not 0 < work_ms <= 28:
            raise ValueError("Board call exceeds the DSP work budget")
        stop = start + len(counts)
        actual = pairs[start:stop]
        if [(len(p.left), len(p.right)) for p in actual] != counts:
            raise ValueError(f"Remeasure the board call starting at item {start}")
        group = actual[0].group
        if group is not None and (group.count != len(counts) or group.work_ms != work_ms or work_ms > 16 or not 0 < group.timeout_ms <= 12):
            raise ValueError(f"Unexpected group budget at item {start}")
        if (group is None and len(counts) != 1) or any(p.group for p in actual[1:]):
            raise ValueError(f"Unexpected group boundary at item {start}")
        start = stop
    if start != len(pairs):
        raise ValueError("Unexpected extra board calls")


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


def decoded_range(decoded):
    """Validate the aligned FP32 fields read together by the ARM decoder."""
    fields = (("rank", 300, 5), ("objects", 301, 51), ("traj", 300, 150), ("lines", 100, 42), ("paths", 18, 12), ("chosen", 1, 30))
    start = end = decoded["rank"].offset
    for key, rows, cols in fields:
        x = decoded[key]
        if (x.pool, x.offset, x.rows, x.cols, x.dtype) != ("outputs", end, rows, cols, "f"):
            raise ValueError(f"Unexpected decoded output layout for {key}")
        end += align(x.size)
    return start, end - start


def export(
    data,
    out,
    count,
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
    stage = out / "stage"
    stage.mkdir(parents=True)
    with (
        package.offline(),
        open_runner(
            data / "prepared.pth",
            data / "encoder",
            exact=exact,
            map_rows=map_rows,
            history_keys=history_keys,
            detection_rows=detection_rows,
            cut=cut,
            first_shared=first_shared,
            tap6=tap6,
            c3_accum=c3_accum,
        ) as runner,
    ):
        heads = runner.backend
        ex = heads.ex
        session = ex.session
        p = heads.program
        if (p.pose.offset, p.pose.size, p.camera.offset, p.camera.size) != (0, 128, 128, 384):
            raise ValueError("Expected contiguous pose and camera inputs")
        outputs = decoded_range(heads.graphs["decoded"][0].results)
        if heads.transfers:
            if outputs != (heads.transfers.begin, heads.transfers.nbytes):
                raise ValueError("Unexpected readback range")
            session.view("rgb", heads.encoder.rgb, dma_only=True)
            session.view("decoded", heads.transfers.readback, dma_only=True)
        else:
            session.view("rgb", heads.encoder.rgb)
            session.view("meta", ex.buffers["input"].at(0, p.pose.size + p.camera.size))
            session.view("decoded", ex.buffers["outputs"].at(*outputs))
        for name in ("first", "odd", "even"):
            heads.begin()
            steps = list(heads.items())
            if heads.transfers:
                check_board_calls(
                    [pair for _, pair in steps],
                    board_calls(first=name == "first", exact=exact, first_shared=first_shared, detection_rows=detection_rows),
                )
            session.program(name, lambda steps=steps: heads.submit(steps))
            # Select the recurrent graph and swap the state buffers.
            heads.pending = (1.0, np.eye(4))
            heads.commit()
        client = Executable("sd-arm", [Path(__file__).with_name("client.c")])
        session.write_package(stage / "model", executable=client)
    write_frames(data / "frames", stage, count)
    (out / "arch").write_text(os.environ["HEXAGON_DSP_ARCH"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--exact", action="store_true", help="Use the earlier board arithmetic without Q10")
    experimental = parser.add_argument_group(
        "Experimental v73 reductions",
        "The default uses all 900 detections, 600 history keys and 100 map lines. Reduced exports change predictions.",
    )
    experimental.add_argument("--map-rows", type=int, choices=(64, 80, 100), default=100, help="Map lines retained after update 2")
    experimental.add_argument(
        "--history-keys", type=int, choices=(384, 600), default=600, help="Leading ranked detection keys for warm temporal attention"
    )
    experimental.add_argument("--detection-rows", type=int, choices=(600, 900), default=900, help="Objects retained after update 3")
    experimental.add_argument("--cut", type=int, choices=(256, 288, 320, 448, 512), default=448, help="Detection queries on the first DSP")
    experimental.add_argument("--first-shared", choices=("4-sample", "5-temporal", "5-sample", "6-temporal"))
    experimental.add_argument("--tap6", action="store_true", help="Experimental six-tap P2 fit using prepared board samples")
    experimental.add_argument("--c3-accum", action="store_true", help="Experimental C3 shortcuts in the board HMX accumulator")
    args = parser.parse_args()
    if not 1 <= args.frames <= 81:
        parser.error("Expected 1 to 81 frames")
    torch.set_num_threads(1)
    boundary = (int(args.first_shared[0]), args.first_shared[2:]) if args.first_shared else None
    export(
        args.data,
        args.out.resolve(),
        args.frames,
        exact=args.exact,
        map_rows=args.map_rows,
        history_keys=args.history_keys,
        detection_rows=args.detection_rows,
        cut=args.cut,
        first_shared=boundary,
        tap6=args.tap6,
        c3_accum=args.c3_accum,
    )
