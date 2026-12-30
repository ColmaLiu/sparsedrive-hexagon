# Run SparseDrive small stage 2

[Prepare the public checkpoint, calibration views and frame inputs](prepare.md).
Use a [configured Hexagon environment](../README.md#environment)
with `HEXAGON_DSP_ARCH=v73` for the SA8650P or `v79` for the SM8750.
Keep `SD_DATA` from preparation and run from the repository root.

```bash
python - <<'PY'
import os
from pathlib import Path

from sparsedrive.device import open_runner
from sparsedrive.frames import load_frame

root = Path(os.environ["SD_DATA"])
with open_runner(root / "prepared.pth", root / "encoder") as runner:
    for i in range(81):
        frame = load_frame(root / "frames" / f"{i:03}.npz")
        result = runner.run(frame)
        print(i, result.outputs["final_planning"], result.milliseconds)
PY
```

The input is six normalized RGB views in FP32 `img` (1, 6, 3, 256, 704),
FP32 `projection_mat` (1, 6, 4, 4), a timestamp in seconds,
`gt_ego_fut_cmd` (1, 3) in right, left, straight order and one
`img_metas` record containing `T_global` and `T_global_inv` (4, 4).
Keep timestamps and transforms in FP64 until computing the differences.
`load_frame` also supplies the image dimensions for the upstream model.

Keep one runner for the whole stream, including the gap between the
two mini validation scenes. Call `runner.reset()` to start a new stream.
The signed 32-bit ID counter can use 900 IDs per frame, so reset before
exceeding 2,386,092 frames even if all intervals are invalid.
For identical motion logits the decoder takes the first maximum, while
PyTorch `topk` may break the tie differently and change the selected plan.

## Execution

The encoder uses fitted INT8 weights, byte RGB and a byte pyramid.
The heads use FP16 matrix products, FP32 geometry and persistent state.
Each perception head refines its predictions six times.

The board uses a fixed-point approximation with ten fractional bits
(Q10) for the base-two exponential in detection, map and motion
attention and in map sampling. Map and motion also use fast vector
math in these kernels. Motion keeps the feed-forward layers separate
so both of their normalizations retain the regular reciprocal square root.

To reproduce `bb96a36` on the board, pass `exact=True` to `open_runner`.
This restores the earlier arithmetic and lets motion fuse map attention
and the feed-forward layers into one kernel. The switch has no effect
on the phone. Use the same setting when [exporting a native package](native.md#export-and-build).

The Session requests performance mode and TURBO_L3 core and bus targets.
The phone also requests DDR performance and 100 µs FastRPC PM QoS.
The board keeps the driver default for PM QoS.

| Target | Workers | Batch schedule |
|---|---|---|
| SA8650P, v73 | 4 on each of domains 3 and 4 | Independent camera lists, parallel detection and map rounds, shared detection queries on recurrent frames, motion and planning, decode |
| SM8750, v79 | 6 on domain 3 | Image with detection 1–2, detection 3–6, map 1–3, map 4–6 with motion, planning and decode |

The board submits one batch per frame. It starts with the two independent
lists of three camera views. Each DSP runs the stem and C2 per view.
C2 keeps a padded feature map in local memory so the matrix unit can
read shifted tiles directly. C3, C4 and C5 each load their filters
once for all three views. A single kernel computes P5 and P4 together.
P3 and P2 each handle three views, writing the smoothed features to
each camera's own output. P3 also saves all three intermediate maps
for P2. Each list has 12 image launches and one metadata transfer.
Detection can start once both lists finish.

The first frame uses three perception pairs.
Later frames use six. On the first frame both callers can start their
third perception list independently. On later frames the map DSP starts
sampling during preparation of the detection history. It finishes the
last map refinement and takes detection queries
448–899 from sampling in the fifth layer onward. It updates the map
cache and prepares the ego feature while domain 3 ranks the objects.
Both domains keep all attention keys. The DSPs exchange aligned rows
by DMA, alternating packet regions on successive sends.
Each domain receives the final features, positions, boxes and logits it lacks.
Domain 3 also gathers quality scores. Separate workers select the next
detection cache and rank objects for motion. Only the tracking IDs and
selection mask still need to travel from domain 3 to domain 4.

Recurrent frames use three FastRPC calls per DSP. The first runs the
cameras and the first perception pair. The second runs independent
detection and map lists through the first stripe exchange. Each list
has a 28 ms work budget and no internal peer wait. The last call covers
the remaining four perception pairs, motion and decode. Within the
first and last calls the DSPs synchronize after each pair and drain
DMA before releasing the peer. Each grouped call allows 16 ms of work
and up to 12 ms of cumulative peer waiting per lane. Export checks
bound packet ranges through each join, including the continuation
on the first frame. The native exporter checks the declared work
budgets and measured list sizes. Remeasure after a
kernel or schedule change. The counts alone cannot predict execution time.

On the board, detection ranks the objects once. The cache and decoder
sort nonnegative FP32 probabilities in four stable byte passes. Equal
scores keep their input order. Motion keys still use raw logits, which
can differ even when the probabilities saturate. Motion processes the
300 decoded rows and the ego vehicle. If the 301st score is at least
0.5 it processes all 900 objects, since collision checking may need
more than the decoded set. Both domains keep the original row IDs and
match tracks against the entire previous frame. The split follows the
selected rows on a 16-row boundary and defaults to 448 for a full pass.

The last perception pair sends the ranges needed for motion. Both
domains then run motion and exchange updated tracks, boxes and
predictions. Domain 4 also sends the final ego feature. Each domain
reconstructs the peer feature history from the matched previous rows
and the full detection features. The last pair splits object and
trajectory decoding on domain 3 from map and plan decoding on domain 4.
They write separate, cache-line-aligned slices of one output view by DMA.
The phone uses ordinary host synchronization.

The runner swaps state after decoding and optional checks. If a
comparison fails while the Session is healthy, retry the frame with the
same runner. The ARM guard allows 40 ms per call on both targets,
including dispatch and thread scheduling. The guard cannot interrupt
an active DSP call.
A timeout closes the Session and discards both generations of device
state. Open a new runner and replay from the stream start, including
each previously committed frame, before retrying the failed frame.
See [native recovery](native.md#if-a-call-times-out). Check the grouping
again for a different camera overlap or system load.

`result.milliseconds["device"]` measures the batch on the target.
`runner.backend.times` breaks it down by item. The total includes
host packing, metadata, transfers, unpacking and the state swap.
It excludes input preprocessing, setup and optional checks.

### Measured configuration

The [native ARM client](native.md) measures from normalized FP32 images
and metadata in memory through decoded outputs and feedback. It includes
ARM packing and transfers and excludes JPEG preprocessing, setup, file
I/O and the PC connection. The Python loop above also incurs PC transport.
We used TileLang 0.1.16, Hexagon SDK 6.6.0.0, Tools 19.0.07 and the
power requests above. Each board client ran four times per load
condition. Each launch started cold and ran frames 000–015. We
discarded the first four frames of each launch.

| Device | Median wall time, ms | p10–p90, ms |
|---|---:|---:|
| Dual SA8650P, Q10 | 47.91 | 47.39–48.61 |
| Dual SA8650P, Q10 and four busy ARM threads | 48.08 | 47.62–48.87 |
| Dual SA8650P, exact | 49.58 | 49.12–50.24 |
| Dual SA8650P, exact and four busy ARM threads | 49.83 | 49.38–50.44 |
| Dual SA8650P, Q10 at `d10f48e` | 48.18 | 47.67–48.70 |
| Dual SA8650P, Q10 at `d10f48e` and four busy ARM threads | 48.39 | 47.90–49.10 |
| Dual SA8650P, QNN `BATCH=3` | 59.87 | 58.80–61.50 |
| Dual SA8650P, QNN `BATCH=3` and four busy ARM threads | 60.68 | 59.94–62.26 |
| SM8750, earlier version | 74.38 | 73.55–75.79 |

On the board we rotated the two TileLang modes with the earlier Q10
version at `d10f48e` and the QNN 2.44 client with custom operators.
QNN ran three views in one camera graph call per DSP (`BATCH=3`).
Each ran once in each position and followed every other client once
within rounds.
We repeated the order under load. The four competing threads were
unpinned at normal priority.

With eight busy ARM threads the default board version completed
68 passes of 81 frames in 304.1 seconds in one session. All 5,508 records
matched the scored output. Peak cumulative waits were 6.77 ms for
the camera group and 4.58 ms for the final group. The longest
of 33,456 FastRPC calls timed on ARM took 31.77 ms, including
9.58 ms when its caller was runnable but waiting for CPU time.
The client and load threads used normal priorities.
No timeout occurred.
The [native client guide](native.md#if-a-call-times-out)
describes a timeout with the earlier guard and how to recover.

The phone numbers refer to the earlier device measurement.
We checked the current Android sources offline. Compared with the
build at `0bd6b6d`, only the kernel that smooths the highest-resolution
feature map (P2) changed. It now processes taller strips.
Two mini validation scenes cannot establish deployment accuracy.

## Checks

The host tests need no dataset. To check the pixel path on hardware,
provide a trusted decoded archive for that target. It contains an ordered
`tokens` array and 17 arrays per frame named `000.boxes_3d`, etc.
The test compares every field of every supplied frame byte for byte.
The same command checks intermediate activations against host convolutions.

```bash
export TL_HEXAGON_DEVICE_TEST=1
export TL_SD_FRAMES="$SD_DATA/frames" TL_SD_PREPARED="$SD_DATA/prepared.pth"
export TL_SD_WEIGHTS="$SD_DATA/encoder" TL_SD_STEM_OUTPUTS="$DECODED_ARCHIVE"
python -m pytest -q -rs tests
```

Set `TL_SD_DUAL=1` on the board for the two-domain DMA check.
The optional upstream comparisons require additional captures from an
initialized FP32 model. Set `TL_SD_GOLDEN` to the directory containing
`000.npz` through `003.npz` with the upstream pyramid, intermediate
predictions, retained state and decoded arrays. These are distinct
from the input frames. Use `compare_golden` only with `FloatHeads`
and its upstream stage and state names. The device runner returns
resident descriptors for intermediate results.

For the sampler test also set `TL_SD_HEAD_INPUTS` to the frame 003
capture directory. Restore the incoming state, then capture the first
deformable aggregation of each upstream head. For detection use N = 900
and P = 13. For map use N = 100 and P = 300. Save the following FP32
NumPy arrays without the batch dimension. Replace N with its numeric
value in each filename.

| File | Shape | Contents |
|---|---|---|
| `xN.npy` | (N, P, 3) | 3D points before camera projection |
| `wN.npy` | (N, P, 6, 4, 8) | Softmax probabilities by point, camera, level and group |
| `yaggN.npy` | (N, 256) | Aggregation before output projection with pyramid features rounded to FP16 |
