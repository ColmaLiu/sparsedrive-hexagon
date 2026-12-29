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
heads, motion, planning and decoding in **58.59 ms per frame** on the SA8650P.
Timing starts with normalized FP32 images and metadata in RAM and includes
packing, transfers and feedback. JPEG preprocessing and setup are outside
the interval.

Median over 48 warm frames per client, alternating all four clients on the
same board. CPU time sums the client's ARM threads. The last column repeats
the rotation with four other ARM threads running integer loops.

| SA8650P, two cDSPs | ms per frame | ARM CPU-ms per frame | ms per frame under load |
|---|---:|---:|---:|
| TileLang | 58.59 | 3.95 | 59.06 |
| Previous TileLang (`bb96a36`) | 80.20 | 3.74 | 81.28 |
| QNN with custom operators | 63.17 | 9.54 | 64.37 |
| QNN with stock operators only | 69.00 | 173.82 | 91.01 |

Both tuned QNN 2.44 clients meet the same accuracy limits. Their code is
separate from the [original QNN comparison](docs/native.md#qnn-comparison)
included here. In that earlier comparison the SM8750 took 74.4 ms with
TileLang, 106.5 ms with QNN W8A16 and 98.3 ms with QNN W8A8. The current
phone package has been built offline. Timing and accuracy for the
phone come from the earlier device run.

On the board all 81 decoded records and recurrent states match `bb96a36`
byte for byte. The table retains the original nuScenes mini scores.

| Metric | FP32 | SA8650P | SM8750 |
|---|---:|---:|---:|
| NDS | 0.4813 | 0.4825 | 0.4801 |
| Detection mAP | 0.4253 | 0.4289 | 0.4255 |
| AMOTA | 0.5577 | 0.5645 | 0.5666 |
| Map mAP | 0.7763 | 0.7704 | 0.7710 |
| Plan L2 (m) | 0.7576 | 0.7666 | 0.7576 |
| Collision rate (%) | 0.2415 | 0.2415 | 0.2415 |

These are two short scenes. They show that the port follows the FP32 model closely, not how
the model performs in deployment.

## Environment

Use the TileLang Hexagon backend at the revision in `TILELANG_COMMIT`,
including its on-device package client. This revision is on the
[`dma-views-independent-batches`](https://github.com/ColmaLiu/tilelang-hexagon/tree/dma-views-independent-batches)
branch until its changes reach the main backend repository. Build it and set up
the SDK and the device as described in its `docs/hexagon_backend.md`. TileLang must be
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
