# SparseDrive on Hexagon

SparseDrive small stage 2 (detection, tracking, online map, motion prediction and planning
from six cameras) on Qualcomm Hexagon NPUs, written with all
kernels in the [TileLang](https://github.com/tile-ai/tilelang) DSL. It runs on two devices:

- SA8650P (Hexagon v73), using both cDSPs
- SM8750 (Hexagon v79)

The image encoder is INT8. The heads use FP16 matrix products with FP32 geometry.
The DSPs keep the model state between frames. ARM keeps the previous pose and timestamp.

## Results

The [native ARM client](docs/native.md) runs the six cameras, both perception
heads, motion, planning and decoding in **47.91 ms per frame** on the SA8650P.
Timing starts with normalized FP32 images and metadata in RAM and includes
packing, transfers and feedback. JPEG preprocessing and setup are outside
the interval.

Median over 48 warm frames per client, alternating all four clients on the
same board. CPU time sums the client's ARM threads. The last column repeats
the rotation with four other ARM threads running integer loops.
See the [timing spread and stress runs](docs/run.md#measured-configuration).

| SA8650P, two cDSPs | ms per frame | ARM CPU-ms per frame | ms per frame under load |
|---|---:|---:|---:|
| TileLang Q10 (default) | 47.91 | 2.44 | 48.08 |
| TileLang exact | 49.58 | 2.44 | 49.83 |
| Previous TileLang Q10 (`d10f48e`) | 48.18 | 2.66 | 48.39 |
| QNN with custom operators (`BATCH=3`) | 59.87 | 7.60 | 60.68 |

The tuned QNN 2.44 client runs three cameras per call on each DSP.
It meets the same accuracy limits. We keep that client separately.
This repository includes the [original QNN comparison](docs/native.md#qnn-comparison).
In that earlier comparison the SM8750 took 74.4 ms with
TileLang, 106.5 ms with QNN W8A16 and 98.3 ms with QNN W8A8. The current
phone sources were checked offline.

We scored the SA8650P Q10 version again on all 81 nuScenes mini validation
frames. Its faster exponential approximation changes low bits of the
outputs compared with `bb96a36`. The current build matched
the scored outputs and recurrent state byte for byte. [Exact mode](docs/run.md#execution)
reproduced `bb96a36` on all 81 frames. Phone timing and the SM8750
accuracy column come from the earlier device run.

| Metric | FP32 | SA8650P | SM8750 |
|---|---:|---:|---:|
| NDS | 0.4813 | 0.4827 | 0.4801 |
| Detection mAP | 0.4253 | 0.4298 | 0.4255 |
| AMOTA | 0.5577 | 0.5725 | 0.5666 |
| Map mAP | 0.7763 | 0.7708 | 0.7710 |
| Plan L2 (m) | 0.7576 | 0.7644 | 0.7576 |
| Collision rate (%) | 0.2415 | 0.1610 | 0.2415 |

These scores cover two short scenes. They measure agreement with the FP32
model on this sample. Deployment accuracy needs a larger evaluation.

## Environment

Use the backend revision in [TILELANG_COMMIT](TILELANG_COMMIT) on the
[TileLang Hexagon fork](https://github.com/ColmaLiu/tilelang-hexagon).
Build the backend and its on-device package client from that revision.
Follow its `docs/hexagon_backend.md` to set up the SDK and device. TileLang must be
importable. Set `HEXAGON_DSP_ARCH` to `v73` for the SA8650P or `v79` for the SM8750.

After moving to another TileLang commit, run all tests on both devices, including the
comparison of all 81 frames, and update `TILELANG_COMMIT`.

## Use

1. [Prepare the weights, calibration views and frames](docs/prepare.md) from the public
   checkpoint and nuScenes mini.
2. [Run the model and its checks](docs/run.md).

The host tests need no device and no dataset:

```bash
python -m pytest tests
```
