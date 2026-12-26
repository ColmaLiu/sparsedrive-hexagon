"""Row kernels shared by perception, motion and decoding."""

from pathlib import Path

from tilelang.hexagon import language as T

SOURCE = Path(__file__).with_name("center.h").read_text()


@T.macro
def warp_box(dst, row, src, old, pose, elapsed):
    """Move the center, heading and velocity into the current ego frame."""
    for j in T.serial(3):
        p = 4 * j
        v = pose[p] * src[old, 8] + pose[p + 1] * src[old, 9] + pose[p + 2] * src[old, 10]
        x = pose[p] * (src[old, 0] + elapsed * src[old, 8])
        y = pose[p + 1] * (src[old, 1] + elapsed * src[old, 9])
        z = pose[p + 2] * (src[old, 2] + elapsed * src[old, 10])
        dst[row, j] = x + y + z + pose[p + 3]
        dst[row, j + 3] = src[old, j + 3]
        dst[row, j + 8] = v
        if j < 2:
            dst[row, 7 - j] = pose[p] * src[old, 7] + pose[p + 1] * src[old, 6]


def rows_kernel(workers, custom=None):
    """Row operations on resident buffers. The scheduler supplies compact lengths."""
    src = SOURCE + Path(__file__).with_name("heads.h").read_text() + Path(__file__).with_name("perception.h").read_text()
    label = "sd_rows"
    if custom:
        label, extra = custom
        src += extra

    @T.prim_func
    def transform(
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
            T.import_source(src)
            T.evaluate(
                T.call_extern(
                    "void",
                    label,
                    y.access_ptr("w"),
                    a.access_ptr("r"),
                    b.access_ptr("r"),
                    c.access_ptr("r"),
                    d.access_ptr("r"),
                    e.access_ptr("r"),
                    op,
                    rows,
                    n,
                    k,
                    start,
                    count,
                    worker,
                    workers,
                )
            )

    return transform
