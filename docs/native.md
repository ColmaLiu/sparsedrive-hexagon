# Native frame timing

The ARM clock starts with six normalized FP32 RGB views and metadata in memory.
It includes input packing, transfers, all DSP and ARM work, temporal feedback
and decoding. It excludes JPEG preprocessing, model setup, file I/O and the
PC connection. Each launch starts with empty history.

## Export and build

Use the [pinned TileLang environment](../README.md#environment) and
[prepared data](prepare.md). Run from the repository root with a new
`OUT` directory outside the checkout for each target. The exporter records
the same runner as Python with an offline Session. It builds the DSP
library and the ARM frame loop together in `stage/model`. The QNN client
uses the same files in `stage/inputs`.

```bash
# HEXAGON_DSP_ARCH=v73 for the board or v79 for the phone
python -m native.export "$SD_DATA" "$OUT"
```

The board package defaults to Q10. Add `--exact` to the export command
for the earlier board arithmetic, equivalent to `open_runner(..., exact=True)`.
Export each mode to its own directory. The phone uses the same kernels
with either setting.

The dual v73 exporter lists reductions in a separate experimental group.
Omit these options to run the full model. The experimental settings
change predictions and do not use retrained weights. Keep each export
in its own directory. The [camera options](../README.md#experimental-v73-exports)
can also change the required preparation steps.

- `--map-rows 80` keeps 80 of the 100 map lines after update two, ranked
  by their highest raw class score. The earlier 64-line cut missed the
  map accuracy limit.
- `--history-keys 384` restricts temporal attention to the leading 384
  cached objects. The cache still holds 600 entries.
- `--detection-rows 600` requires that history setting and a split of
  256, 288 or 320. After update three the DSP selects 600 of the 900
  rows by highest class score, breaking ties by original index. It keeps
  those rows in original order through motion. The surviving positions
  in the history prefix select past features. Tracking IDs preserve
  gaps from the original 900 rows.
- With `--cut 288 --first-shared 5-sample`, both DSPs start sharing
  detection at the layer 5 sampler, with 288 and 312 queries.

We used Hexagon SDK 6.6.0.0 and Tools 19.0.07. The board needs
`aarch64-linux-gnu-g++` and `TILELANG_HEXAGON_LINUX_RPC_LIB_DIR` for its
FastRPC libraries. Set `TILELANG_HEXAGON_HLOS=linux` for the board.
The phone uses Android NDK r25c. Allow about 1.2 GiB
for each 81-frame export and again for temporary device storage.

Opening the package allocates the buffers, loads the weights and runs
the fixed queries. The client reports this startup time as `open_ms`.
On the board, three ARM helpers convert the pixels directly into one
DMA-only input view. Metadata follows the six images. Each cDSP imports it
during its camera pass. On the phone two helpers convert in place while
the runtime synchronizes the RGB view, then copy the bytes into it.

The client runs `first` once and alternates `odd` and `even` to exchange
the state buffers. Each `native` line gives the frame index, total time
and batch item times in ms. The board reports six items at reset and
nine on later frames. Reset uses one call per item on each DSP.
For a recurrent board frame, sum items 0–1 for the camera and
preparation call and 3–8 for the detection, motion and decode call.
Within each group, the interior intervals use DSP completion times
and the last interval includes dispatch and drain. Item 2 is a single
call per DSP with no peer wait. It has a planned work budget of 28 ms.
The phone reports four throughout. The launchers record
the target in `arch` so the checker can validate the schedule and guard.

## Run and compare

Set `SERIAL` to an adb serial or `DEST` to a key-authenticated SSH destination
with a known host key. The launchers use a fresh directory under
`/data/local/tmp/sparsedrive` and copy back the results before removing it.
Choose one launcher and a new local directory for each run.

```bash
run=(bash native/phone.sh "$SERIAL" "$OUT")
# For the board use run=(bash native/board.sh "$DEST" "$OUT")
"${run[@]}" "$OUT/check" 81
python native/check.py --archive "$DECODED_ARCHIVE" "$OUT/check"
```

Use a [decoded archive](run.md#checks) from the same target, arithmetic mode and frame order.
To make one with the [Python runner](run.md), export `DECODED_ARCHIVE`
as a new `.npz` path, import NumPy as `np`, set
`tokens, arrays = [], {}` before the loop and replace its print with

```python
with np.load(root / "frames" / f"{i:03}.npz") as data:
    tokens.append(data["input.token"].item())
arrays.update({f"{i:03}.{k}": v.copy() for k, v in result.outputs.items()})
```

After the loop call `np.savez(os.environ["DECODED_ARCHIVE"], tokens=tokens, **arrays)`.
The checker matches all 17 arrays byte for byte, including the growing history.
The ARM guard is 40 ms per call on both targets.
The guard cannot interrupt work already running on a DSP.

### If a call times out

Each group on the board reserves up to 12 ms per lane for peer waits
across all its internal barriers. The planned work takes up to 16 ms.
The ARM guard includes scheduling, dispatch and return. A delayed
caller can trip it even if the DSP finished its work in time.

With eight competing ARM threads, an earlier 24 ms guard timed out on
item 2, a separate detection and map call. Both callers returned. The
client reported `odd batch item 2 failed: timed out`. The program name
and zero-based item identify the failure.

The client skips unpacking and writing that frame. It leaves the previous
ARM pose and timestamp unchanged, stops the packing threads, closes the
broken session and returns a failure status. Treat the output file as incomplete.

Opening the package again restores the initial buffers. The previous
DSP histories and attention keys are gone. The decoded records do not
contain those features. To continue, launch the client again with the
same inputs from frame 000 through the failed frame and any later frames
you need. Keep the gap between scenes in the replay. If a downstream
consumer has already accepted some frames, suppress their replayed
outputs and resume delivery at the first uncommitted frame. The client
does not save a restart checkpoint.

## QNN comparison

Use QAIRT **2.44.0.260225** (QNN 2.44.0.260225143659). Set `QNN_SDK_ROOT`
to its installation and activate its Linux x86-64 tools and Python environment
(Python 3.10, NumPy 1.26.4, ONNX 1.16.2). Set `TORCH_PYTHON` to the Python
executable used for preparation and `ANDROID_NDK_ROOT` for the phone.
These are the original W8A16 and W8A8 baselines. The QNN client in the
board results uses custom operators and runs three views in one graph
call per DSP (`BATCH=3`). That client is outside this repository.
The build below reads the original checkpoint, calibrates
on 48 views and stages the required libraries from your SDK locally.
The two baselines use 8-bit encoder weights, 8- or 16-bit activations,
FP16 heads and ARM sampling. The board splits the joint graph across
two DSPs. The phone fuses the ego encoder.
QNN requests maximum bus and core corners, 40 µs sleep latency and, for
W8A8, 100 µs RPC latency. Only the phone uses polling. TileLang uses the
[runner power settings](run.md#execution).

```bash
bash native/qnn/build.sh "$CHECKPOINT" "$SD_DATA" "$OUT"
for variant in w8a16 tilelang w8a8; do "${run[@]}" "$OUT/$variant-1" 16 "$variant"; done
for variant in w8a8 tilelang w8a16; do "${run[@]}" "$OUT/$variant-2" 16 "$variant"; done
python native/check.py --archive "$DECODED_ARCHIVE" "$OUT"/tilelang-{1,2}
for v in w8a16 w8a8; do python native/check.py --qnn "$v" "$OUT"/"$v"-{1,2}; done
```

For TileLang alone use just the two `tilelang` launches and the archive check.
Each launch runs frames 000–015. The checker drops four warm-ups per launch
and prints the pooled median and 10th and 90th percentiles in ms (24 frames).
QNN uses different arithmetic, so `--qnn` checks record counts and reports
timing only.
