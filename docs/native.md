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
library and the ARM frame loop together in `stage/model`. The QNN clients
use the same files in `stage/inputs`.

```bash
# HEXAGON_DSP_ARCH=v73 for the board or v79 for the phone
python -m native.export "$SD_DATA" "$OUT"
```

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

Use a [decoded archive](run.md#checks) from the same build, target and frame order.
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

The two board clients share a camera encoder, motion graphs and ARM
decoder. The encoder uses byte weights and outputs, with 16-bit
intermediate residuals in ResNet stages C3 and C5. The heads use FP16
matrix products. The `stock` client samples the feature maps on ARM and
runs one camera view per call. The `custom` client uses an HVX operator
package for sampling and runs three views per call. Both use two cDSPs,
four HVX workers per DSP, 8 MiB of local memory per graph, maximum bus
and core corners, 40 µs sleep latency and 100 µs RPC latency.

Each DSP processes 150 selected objects and one overlapping row in
groups of 80 and 71. If any excluded object has confidence at least
0.5, motion prediction uses the full 900 objects instead. Each launch
maintains its own history.

### Build the clients

Start with the v73 export above and keep `CHECKPOINT`, `SD_DATA`, `OUT`,
`HEXAGON_SDK_ROOT` and `TILELANG_HEXAGON_LINUX_RPC_LIB_DIR` set.
Use the Linux ARM64 GCC and G++ cross-compilers, a host G++ with
`_Float16` support and QAIRT **2.44.0.260225**. Before switching to the
QAIRT environment, set `TORCH_PYTHON` to the absolute path of the
[preparation interpreter](prepare.md). Set `QNN_SDK_ROOT` to your SDK,
activate its x86-64 tools and Python environment (Python 3.10,
NumPy 1.26.4, ONNX 1.16.2). Use the Hexagon SDK and Tools versions above.

```bash
export PATH="$QNN_SDK_ROOT/bin/x86_64-linux-clang:$PATH"
export PYTHONPATH="$QNN_SDK_ROOT/lib/python"
export LD_LIBRARY_PATH="$QNN_SDK_ROOT/lib/x86_64-linux-clang:${LD_LIBRARY_PATH:-}"
bash native/qnn/build.sh "$CHECKPOINT" "$SD_DATA" "$OUT" all
```

Use `stock` or `custom` in place of `all` for one client. The script
calibrates residuals on the 48 prepared training views, imports the
fitted encoder and extracts head weights from the original checkpoint.
It builds the graphs locally and stages the clients, contexts and runtime
libraries in `$OUT/stage/qnn`. Allow 2.5 GiB of RAM and 1 GiB of scratch
space beyond the native export. Allow 2 GiB free on the board for
an 81-frame run.

The custom build generates FastRPC stubs with `qaic`. On this board the
unsigned process domain requires a CRC covering loadable segments and
zero-filled memory. The build adds it to the helper and operator libraries.
The helper loads the operators with immediate symbol resolution on each
DSP before QNN registers them. A cold lazy load fails on this runtime.

### Check and run

Check the custom kernels in the v73 simulator, then run an eight-row
anchor update on each DSP. Skip these two checks for a stock-only build.

```bash
tools="$HEXAGON_SDK_ROOT/tools/HEXAGON_Tools/19.0.07/Tools/bin"
"$tools/hexagon-sim" -mv73 --simulated_returnval "$OUT/qnn-sim"
run=(bash native/board.sh "$DEST" "$OUT")
"${run[@]}" "$OUT/package-check" 1 custom-check
```

For a single launch, choose a client and a new result directory.

```bash
run=(bash native/board.sh "$DEST" "$OUT")
"${run[@]}" "$OUT/custom-16" 16 custom
python native/check.py --qnn custom "$OUT/custom-16"
"${run[@]}" "$OUT/stock-16" 16 stock
python native/check.py --qnn stock "$OUT/stock-16"
```

Each `e2e` line gives the frame index, wall time and longest graph call
on each DSP in ms. The `cpu` line gives total ARM process time across
threads. The checker validates frame counts and timings, and prints the
SHA-256 of `outputs.raw` including warm-ups. Use `--sha256` to require
a specific digest. QNN stores IDs as floats, so compare QNN runs against
their own records.

| Client | Frames | Expected SHA-256 |
|---|---:|---|
| custom | 16 | `af495f9cdf6b8f2b03079d67b9df27dd2b8c1401f6547388b22318db8a26a656` |
| stock | 16 | `b0b0ebfdcbad09cc771f8b88b67f476c4247698dd01e136ffc51ab92f92438c5` |
| custom | 81 | `10652a9db5f7f87a6dd81a9cfd57fb571fa0492a96551b259779fa36638f8d56` |
| stock | 81 | `b82bca172df854abd04375e3a762ddff20f22e57f3806852d24aac2ffe9bcc41` |

### Repeat the three-client comparison

Use the TileLang archive described above. Run all six client orders at
idle and again with four normal-priority ARM threads doing integer work.
The launcher stages one copy per rotation. Each client starts six times
and runs frames 000–015 each time. Discard four warm-ups per launch,
leaving 72 wall times per client and load condition.

```bash
for mode in idle busy; do
    dir="$OUT/$mode"
    bash native/board.sh "$DEST" "$OUT" "$dir" 16 "$mode"
    python native/check.py --archive "$DECODED_ARCHIVE" "$dir"/tilelang-*
    for client in custom stock; do
        python native/check.py --qnn "$client" "$dir"/"$client"-*
    done
done
```

The [board measurements](run.md#measured-configuration) gave idle and
busy medians of 60.18 and 61.27 ms for custom operators, 69.69 and
91.69 ms for stock operators, and 48.03 and 48.30 ms for TileLang.
The earlier W8A16 and W8A8 client is in commit `38d752b`. Its medians
were 132.92 and 126.80 ms on SA8650P and 106.54 and 98.31 ms on SM8750.
The tuned clients target SA8650P only.
