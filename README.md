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
heads, motion, planning and decoding in **48.03 ms per frame** on the SA8650P.
Timing starts with normalized FP32 images and metadata in RAM and includes
packing, transfers and feedback. JPEG preprocessing and setup are outside
the interval.

Each median covers 72 warm frames per client. The three clients ran in
all six orders on the same board. CPU time sums the client's ARM threads.
The last column repeats the runs with four other ARM threads running
integer loops.
See the [timing spread and stress runs](docs/run.md#measured-configuration).

| SA8650P, two cDSPs | ms per frame | ARM CPU-ms per frame | ms per frame under load |
|---|---:|---:|---:|
| TileLang | 48.03 | 2.78 | 48.30 |
| QNN with custom operators | 60.18 | 8.34 | 61.27 |
| QNN with stock operators | 69.69 | 176.93 | 91.69 |

Both QNN 2.44 clients are tuned for this board and meet the same accuracy
limits. The stock client samples image features on the ARM cores. The
other client samples them on the DSPs with its own operators.

**The sources of these two QNN clients are not in this repository, so the
two QNN rows cannot be reproduced from it.** It does include an
[earlier QNN client](docs/native.md#qnn-comparison) with stock operators
and its build script. In that earlier comparison the SM8750 took 74.4 ms
with TileLang, 106.5 ms with QNN W8A16 and 98.3 ms with QNN W8A8. The
current phone sources were checked offline.

The SA8650P scores cover all 81 nuScenes mini validation frames.
The current build matched the scored outputs and recurrent state
byte for byte. Phone timing and the SM8750 accuracy column come from
the earlier device run.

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

Use the revision in [TILELANG_COMMIT](TILELANG_COMMIT) from
[TileLang Hexagon](https://github.com/xwhzz/tilelang-hexagon).
Build the backend and its on-device package client from that revision.
Follow its `docs/hexagon_backend.md` to set up the SDK and device. TileLang must be
importable. Set `HEXAGON_DSP_ARCH` to `v73` for the SA8650P or `v79` for the SM8750.

The last SparseDrive commit that supports `--exact` is `f60966f`.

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
