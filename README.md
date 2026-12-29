# SparseDrive on Hexagon

SparseDrive small stage 2 (detection, tracking, online map, motion prediction and planning
from six cameras) on Qualcomm Hexagon NPUs, written with all
kernels in the [TileLang](https://github.com/tile-ai/tilelang) DSL. It runs on two devices:

- SA8650P (Hexagon v73), using both cDSPs
- SM8750 (Hexagon v79)

The image encoder is INT8. The heads use FP16 matrix products with FP32 geometry.
All state between frames stays on the device.

## Results

Time per frame in the original [native ARM client](docs/native.md), from six normalized FP32 images in memory to decoded
outputs and updated state. JPEG decoding and resizing are not included. The table reports medians in ms
over 48 measured frames per client. We alternated launches with both QNN 2.44 variants.

| Device | This repository | QNN W8A16 | QNN W8A8 |
|---|---:|---:|---:|
| SA8650P, two cDSPs | 78.2 | 132.9 | 126.8 |
| SM8750 | 74.4 | 106.5 | 98.3 |

These two QNN versions sample image features on the ARM cores with floating-point code.
W8A8 adds a collision. Tuned QNN clients are faster than this repository on the SA8650P.
One later rotation, medians over 48 frames:

| SA8650P, two cDSPs | ms per frame | ARM CPU-ms per frame |
|---|---:|---:|
| QNN with custom operators | 63.7 | 9.4 |
| QNN with stock operators only | 69.3 | 171.9 |
| This repository | 80.4 | 3.7 |

With four busy ARM threads beside them these take 64.4, 90.6 and 81.5 ms. Both tuned QNN
clients meet the same accuracy limits. Their code is not part of this repository, and they have not run on the SM8750.

Accuracy on the 81 validation frames of nuScenes mini, one run per device:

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
including its on-device package client. Build it and set up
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
