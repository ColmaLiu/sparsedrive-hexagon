"""Check native output records in frame order and pool timings across launches."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

# TileLang stores IDs by bit pattern. QNN uses numeric floats for IDs too.
# Both formats have the same record size. Only TileLang uses the array views.
RECORD = np.dtype(
    [
        ("boxes_3d", "<f4", (300, 10)),
        ("scores_3d", "<f4", (300,)),
        ("labels_3d", "<f4", (300,)),
        ("cls_scores", "<f4", (300,)),
        ("instance_ids", "<i4", (300,)),
        ("vectors", "<f4", (100, 20, 2)),
        ("scores", "<f4", (100,)),
        ("labels", "<f4", (100,)),
        ("trajs_3d", "<f4", (300, 6, 12, 2)),
        ("trajs_score", "<f4", (300, 6)),
        ("planning", "<f4", (3, 6, 6, 2)),
        ("planning_score", "<f4", (3, 6)),
        ("final_planning", "<f4", (6, 2)),
        ("anchor_queue", "<f4", (300, 4, 10)),
        ("period", "<f4", (300,)),
        ("ego_anchor_queue", "<f4", (1, 4, 10)),
        ("ego_period", "<f4", (1,)),
    ]
)


def verify(folder, reference):
    tokens = (folder / "tokens").read_text().splitlines()
    path = folder / "outputs.raw"
    if not tokens or path.stat().st_size != len(tokens) * RECORD.itemsize:
        raise ValueError(f"Wrong record count in {path}")
    if reference is not None:
        if list(reference["tokens"][: len(tokens)]) != tokens:
            raise ValueError(f"Token mismatch in {folder}")
        for i, record in enumerate(np.memmap(path, dtype=RECORD, mode="r")):
            for key in RECORD.names:
                name = f"{i:03}.{key}"
                array = record[key]
                if key in ("anchor_queue", "ego_anchor_queue"):
                    array = array[:, -min(i + 1, 4) :]
                if key in ("labels_3d", "labels", "period", "ego_period", "instance_ids"):
                    integers = array.astype(np.int64)
                    if not np.array_equal(array, integers):
                        raise ValueError(f"Invalid integer in {folder} at {name}")
                    array = integers
                expected = reference[name]
                if array.shape != expected.shape or array.dtype != expected.dtype or array.tobytes() != expected.tobytes():
                    raise ValueError(f"Mismatch in {folder} at {name}")
        print(f"{folder} matched {len(tokens)} tokens and {len(tokens) * len(RECORD.names)} arrays byte for byte")

    # Older runs did not record the target. Keep the common limit for those.
    target = folder / "arch"
    arch = target.read_text().strip() if target.is_file() else None
    if arch not in (None, "v73", "v79"):
        raise ValueError(f"Unknown target in {folder}")
    times = []
    prefix = "e2e " if reference is None else "native "
    for line in (folder / "log").read_text().splitlines():
        if line.startswith(prefix):
            _, index, wall, *items = line.split()
            if int(index) != len(times) or not 0 < float(wall) < np.inf:
                raise ValueError(f"Invalid timing at {line}")
            if reference is not None:
                if arch == "v73" and len(items) != (9 if times else 6):
                    raise ValueError(f"Unexpected board schedule at {line}")
                if arch == "v79" and len(items) != 4:
                    raise ValueError(f"Unexpected phone schedule at {line}")
                limit = 40
                if not items or any(not 0 < float(t) < limit for t in items):
                    raise ValueError(f"Invalid DSP item at {line}")
                if arch == "v73" and times:
                    for group in (items[:2], items[3:]):
                        if sum(map(float, group)) >= limit:
                            raise ValueError(f"Invalid grouped DSP call at {line}")
            elif len(items) != 2 or not all(0 < float(t) < 40 for t in items):
                raise ValueError(f"Invalid QNN graph timing at {line}")
            times.append(float(wall))
    if len(times) != len(tokens):
        raise ValueError(f"Incomplete timing log in {folder}")
    return times


def process_times(folder, frames):
    cpu = []
    for line in (folder / "log").read_text().splitlines():
        if line.startswith("cpu "):
            _, index, ms = line.split()
            if int(index) != len(cpu) or not 0 < float(ms) < np.inf:
                raise ValueError(f"Invalid CPU time at {line}")
            cpu.append(float(ms))
    if len(cpu) != frames:
        raise ValueError(f"Missing CPU times in {folder}")
    return cpu


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path, help="TileLang decoded outputs.npz for this device")
    source.add_argument("--qnn", choices=["stock", "custom"], help="Check QNN frame and graph timings")
    parser.add_argument("--sha256", help="Expected SHA-256 of each raw output file")
    parser.add_argument("--warmup", default=4, type=int)
    args = parser.parse_args()
    timings = []
    cpu = []
    for directory in args.runs:
        if (directory / "variant").read_text().strip() != (args.qnn or "tilelang"):
            parser.error("Use one variant per comparison")
        if args.archive:
            with np.load(args.archive, allow_pickle=False) as archive:
                times = verify(directory, archive)
        else:
            times = verify(directory, None)
            cpu.extend(process_times(directory, len(times))[args.warmup :])
        if args.qnn or args.sha256:
            digest = hashlib.sha256((directory / "outputs.raw").read_bytes()).hexdigest()
            print(f"{directory} SHA-256 {digest}")
            if args.sha256 and args.sha256 != digest:
                parser.error(f"Output digest mismatch in {directory}")
        if not 0 <= args.warmup < len(times):
            parser.error("Warm-up must leave at least one frame per run")
        timings.extend(times[args.warmup :])
    median, low, high = np.percentile(timings, [50, 10, 90])
    print(f"{args.qnn or 'tilelang'} {len(timings)} frames, median [p10, p90] {median:.2f} [{low:.2f}, {high:.2f}] ms")
    if cpu:
        print(f"Median ARM CPU time {np.median(cpu):.2f} ms per frame")


if __name__ == "__main__":
    main()
