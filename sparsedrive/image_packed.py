"""Packed image groups, from pixel bytes to UINT8 features."""

from math import prod

import numpy as np
from tilelang.hexagon.runtime.env import current_environment

from .image_stem8 import pack_rgb8, stem8, stem_parameters
from .image import LEVELS, PIXELS, STARTS, ARENA_SHAPE, image_graph, quant_range, read_layer
from .image_pyramid import lateral_size, pyramid, pyramid_parameters
from .image_residual import DEPTH, geometry, parameters, residual


def packed_kernels(*, tap6=False, c3_accum=False):
    if (tap6 or c3_accum) and current_environment().get("HEXAGON_DSP_ARCH") != "v73":
        raise ValueError("Six-tap P2 and accumulator C3 require the v73 encoder")
    kernels = [(stem8(), [2])]
    kernels.extend((residual(level, c3_accum=c3_accum), [3]) for level in range(2, 6))
    if current_environment().get("HEXAGON_DSP_ARCH") == "v73":
        from .image_small import small_pyramid
        from .image_fine import fine_pyramid

        kernels.append((small_pyramid, [6, 7, 8, 9]))
        kernels.extend([(fine_pyramid(3), [4, 5, 6, 7]), (fine_pyramid(2, tap6=tap6), [5, 6, 7])])
    else:
        kernels.extend((pyramid(level), [4, 5]) for level in (5, 4))
        kernels.extend([(pyramid(3), [4, 5]), (pyramid(2), [5])])
    return kernels


class PackedEncoder:
    """One group of three views per cDSP on the board, both groups on the phone."""

    rgb_bytes = 256 * 704 * 3
    pixel_bytes = 256

    def __init__(self, session, weights, ranges, *, start=0, dual=False, frame_input=False, tap6=False, c3_accum=False):
        if "rgb" in ranges or tuple(ranges.get("pixel_rgb", ())) != (0, 255):
            raise ValueError("Pixel RGB requires the full pixel range")
        if dual and tuple(session.domains) != (3, 4):
            raise ValueError("Expected domains 3 and 4 for two cDSPs")
        self.session = session
        self.dual = dual
        self.batched = current_environment().get("HEXAGON_DSP_ARCH") == "v73"
        count = 8 if self.batched else 9
        self.fn = session.kernels[start : start + count]
        if len(self.fn) != count:
            raise ValueError(f"Expected {count} packed kernels")
        if self.fn[0].plans[0].nbytes != self.rgb_bytes:
            raise ValueError("Wrong stem input type")
        if self.fn[1].plans[2].nbytes != geometry(2)[-1] * DEPTH[0]:
            raise ValueError("Wrong bottleneck parameters")
        if self.fn[4].plans[0].nbytes != 3 * lateral_size(4) * 4:
            raise ValueError("Expected three C5 views")
        self.q = {key: quant_range(*value) for key, value in ranges.items()}
        if self.q["pool"][1]:
            raise ValueError("Pool input must have zero point zero")

        self.quantization = np.array([self.q[f"p{i}"] for i in range(2, 6)], dtype="<f4").T.copy()
        if self.fn[-1].plans[5].nbytes != self.pixel_bytes * prod(LEVELS[0]):
            raise ValueError("Wrong pyramid output type")

        def bind(data):
            size = sum(item.nbytes for item in data)
            buf = session.buffer(size)
            pieces = []
            offset = 0
            for item in data:
                part = buf.at(offset, item.nbytes)
                part.write(item)
                pieces.append(part)
                offset += item.nbytes
            return tuple(pieces)

        self.stem = bind([stem_parameters(*read_layer(weights, next(image_graph())), self.q)])
        self.res = {}
        self.pyr = {}
        self.backbone = {}
        for level in range(2, 6):
            proj, blocks = parameters(weights, self.q, level, c3_accum=c3_accum)
            lateral, smooth = pyramid_parameters(weights, self.q, level)
            if level == 2 and tap6:
                from .image_tap6 import refit

                smooth = refit(smooth, weights, self.q["l2"][1])
            if (level == 2 and smooth.nbytes != self.fn[-1].plans[3].nbytes) or blocks.nbytes != self.fn[level - 1].plans[2].nbytes:
                raise ValueError("Camera parameters do not match the selected kernels")
            self.res[level] = bind([proj, blocks])
            self.pyr[level] = bind([lateral, smooth])
            self.backbone[level] = session.buffer(6 * lateral_size(level) * (1 << (level - 2)))
        self.rgb = session.buffer(6 * self.rgb_bytes + (512 if frame_input else 0), dma_only=frame_input)
        self.arena = session.buffer(prod(ARENA_SHAPE))
        self.scratch = []
        l3_bytes = (3 if self.batched else 1) * lateral_size(3)
        for rank in range(2 if dual else 1):
            # The pooled view expires before the coarsest lateral sum.
            self.scratch.append((session.buffer(lateral_size(2), processes=[rank]), session.buffer(l3_bytes, processes=[rank])))

    def write_images(self, images):
        """Upload six normalized FP32 views in the input format of the bound stem."""
        self.rgb.write(pack_rgb8(images))

    def camera(self, camera):
        """Every third view finishes the three pyramids."""
        if not 0 <= camera < 6:
            raise ValueError("Expected camera 0 to 5")
        rank = camera // 3 if self.dual else 0
        scratch = self.scratch[rank]
        rgb = self.rgb.at(camera * self.rgb_bytes, self.rgb_bytes)
        x = scratch[0].at(0, 64 * 176 * 64)
        yield "stem", (self.fn[0], rank, (rgb, *self.stem, x))
        for level in range(2, 3 if self.batched else 5):
            buf = self.backbone[level]
            size = buf.nbytes // 6
            y = buf.at(camera * size, size)
            yield f"c{level}", (self.fn[level - 1], rank, (x, *self.res[level], y, DEPTH[level - 2]))
            x = y

        # Finish all three backbones before starting the pyramids.
        if (camera + 1) % 3:
            return
        first = camera - 2

        def group(level):
            buf = self.backbone[level]
            size = buf.nbytes // 6
            return buf.at(first * size, 3 * size)

        c4, c5 = group(4), group(5)
        if self.batched:
            yield "c3", (self.fn[2], rank, (group(2), *self.res[3], group(3), DEPTH[1]))
            yield "c4", (self.fn[3], rank, (group(3), *self.res[4], c4, DEPTH[2]))
        yield "c5", (self.fn[4], rank, (c4, *self.res[5], c5, DEPTH[3]))
        if self.batched:
            # One contiguous P4+P5 slice per camera. Keep all three L4
            # maps in the expired pool buffer until the last P3 reads it.
            size = lateral_size(4)
            lo = scratch[0].at(0, 3 * size)
            dst = [
                self.arena.at((i * PIXELS + STARTS[2]) * self.pixel_bytes, (PIXELS - STARTS[2]) * self.pixel_bytes)
                for i in range(first, camera + 1)
            ]
            args = (c5, *self.pyr[5], c4, *self.pyr[4], lo, *dst, self.q["l5"][1], self.q["l4"][1])
            yield "p54", (self.fn[5], rank, args)
            # The three L4 maps feed P3, then the three L3 maps feed P2.
            # Smoothing writes directly into each camera's own output slice.
            for level in (3, 2):
                hi = lo
                lo = scratch[level % 2].at(0, (3 if level == 3 else 1) * lateral_size(level))
                dst = [
                    self.arena.at((i * PIXELS + STARTS[level - 2]) * self.pixel_bytes, prod(LEVELS[level - 2]) * self.pixel_bytes)
                    for i in range(first, camera + 1)
                ]
                args = (group(level), hi, *self.pyr[level], lo, *dst, self.q[f"l{level}"][1])
                yield f"p{level}", (self.fn[1 - level], rank, args)
        else:
            for view in range(first, camera + 1):
                yield from self._pyramid(view, rank, scratch, scratch[0].at(0, lateral_size(6)))

    def _pyramid(self, camera, rank, scratch, hi):
        for level in range(5, 1, -1):
            lo = scratch[level % 2].at(0, lateral_size(level))
            dst = self.arena.at((camera * PIXELS + STARTS[level - 2]) * self.pixel_bytes, prod(LEVELS[level - 2]) * self.pixel_bytes)
            size = self.backbone[level].nbytes // 6
            features = self.backbone[level].at(camera * size, size)
            yield f"p{level}", (self.fn[1 - level], rank, (features, hi, *self.pyr[level], lo, dst, self.q[f"l{level}"][1]))
            hi = lo

    def stages(self, camera):
        if self.dual:
            if not 0 <= camera < 3:
                raise ValueError("Expected the first camera of a pair")
            return [(name, [a, b]) for (name, a), (_, b) in zip(self.camera(camera), self.camera(camera + 3), strict=True)]
        return list(self.camera(camera))
