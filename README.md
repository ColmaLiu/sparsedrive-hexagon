# SparseDrive on Hexagon

SparseDrive small stage 2 (detection, tracking, online map, motion prediction and planning
from six cameras) on Qualcomm Hexagon NPUs, written in
[TileLang](https://github.com/tile-ai/tilelang). It runs on two devices:

- SA8650P (Hexagon v73), using both cDSPs
- SM8750 (Hexagon v79)

The image encoder is INT8. The heads use FP16 matrix products with FP32 geometry.
All state between frames stays on the device.

## Results

Time per frame in a native ARM client, from six normalized FP32 images in memory to decoded
outputs and updated state. JPEG decoding and resizing are not included. Medians in ms, with
QNN 2.44 measured in alternating runs. Two later speedups are not in these numbers.

| Device | This repository | QNN W8A16 | QNN W8A8 |
|---|---:|---:|---:|
| SA8650P, two cDSPs | 77.2 | 133.7 | 125.7 |
| SM8750 | 77.9 | 105.8 | 99.8 |

QNN W8A16 is the fastest QNN version that meets our accuracy limits. W8A8 adds a collision.

Accuracy on the 81 validation frames of nuScenes mini, one run per device:

| Metric | FP32 | SA8650P | SM8750 |
|---|---:|---:|---:|
| NDS | 0.4813 | 0.4824 | 0.4834 |
| Detection mAP | 0.4253 | 0.4295 | 0.4287 |
| AMOTA | 0.5577 | 0.5658 | 0.5616 |
| Map mAP | 0.7763 | 0.7704 | 0.7705 |
| Plan L2 (m) | 0.7576 | 0.7596 | 0.7634 |
| Collision rate (%) | 0.2415 | 0.1610 | 0.1610 |

These are two short scenes. They show that the port follows the FP32 model closely, not how
the model performs in deployment.

## Environment

The code needs the Hexagon backend of TileLang at the commit in `TILELANG_COMMIT`, currently on
the `sparsedrive` branch of <https://github.com/ColmaLiu/tilelang-hexagon>. Build it and set up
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
