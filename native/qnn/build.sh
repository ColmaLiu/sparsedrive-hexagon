#!/usr/bin/env bash
# Build both image precisions and their shared FP16 heads with QAIRT.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
checkpoint=$(realpath "${1:?pass the stage-2 checkpoint}")
data=$(realpath "${2:?pass the prepared data directory}")
out=$(realpath "${3:?pass the native export directory}")
arch=$(cat "$out/arch")
stage=$out/stage/qnn
sdk=${QNN_SDK_ROOT:?set QNN_SDK_ROOT to the QAIRT installation}
mkdir -p "$stage/contexts" "$stage/models"
flags=(-O3 -std=c++17 -fno-exceptions -fno-rtti -I"$sdk/include/QNN" "$src/runner.cc" -pthread -ldl -lm -o "$stage/runner")
case $arch in
    v79)
        soc=69; hvx=6; abi=aarch64-android
        toolchain=${ANDROID_NDK_ROOT:?set ANDROID_NDK_ROOT}/toolchains/llvm/prebuilt/linux-x86_64
        "$toolchain/bin/aarch64-linux-android30-clang++" "${flags[@]}" -static-libstdc++
        cp "$toolchain/sysroot/usr/lib/aarch64-linux-android/libc++_shared.so" "$stage/"
        ;;
    v73)
        soc=52; hvx=4; abi=aarch64-oe-linux-gcc11.2
        aarch64-linux-gnu-g++ -DBOARD "${flags[@]}"
        ;;
    *) echo "Unknown export architecture" >&2; exit 1 ;;
esac
cp "$sdk/lib/$abi/"libQnn{System,Htp,HtpV${arch#v}Stub}.so \
   "$sdk/lib/hexagon-$arch/unsigned/libQnnHtpV${arch#v}Skel.so" "$stage/"
if [[ ${4:-} == --client-only ]]; then exit 0; fi

mkdir -p "$out/qnn-build/models"
cd "$out/qnn-build"
"${TORCH_PYTHON:-python}" - "$checkpoint" <<'PY'
import sys
import numpy as np
import torch

state = torch.load(sys.argv[1], weights_only=True, map_location="cpu", mmap=True)["state_dict"]
for group, prefix in [("image", ("img_backbone.", "img_neck.")), ("heads", "head.")]:
    np.savez(f"models/{group}.npz", **{k: t.numpy() for k, t in state.items() if k.startswith(prefix)})
PY

python "$src/image.py"
python "$src/heads.py" "$arch"
cp models/static.bin "$stage/models/"
views=("$data"/cal/cal_*.raw)
[[ ${#views[@]} == 48 ]] || { echo "Expected 48 calibration views" >&2; exit 1; }
printf '%s\n' "${views[@]}" > cal.txt

context() {
    local graph=$1 name=$2
    cat > htp.json <<JSON
{"graphs":[{"graph_names":["$graph"],"vtcm_mb":8,"hvx_threads":$hvx,"O":3}],
 "devices":[{"device_id":0,"dsp_arch":"$arch","pd_session":"unsigned","soc_id":$soc}]}
JSON
    cat > config.json <<JSON
{"backend_extensions":{"shared_library_path":"libQnnHtpNetRunExtensions.so","config_file_path":"htp.json"}}
JSON
    qnn-context-binary-generator --backend libQnnHtp.so --model libQnnModelDlc.so \
        --dlc_path "models/$name.dlc" --output_dir "$stage/contexts" --binary_file "$name" \
        --config_file config.json --input_output_tensor_mem_type memhandle --log_level info
}

opts=(--source_model_input_layout rgb NCHW --desired_input_layout rgb NHWC)
for level in p2 p3 p4 p5; do
    opts+=(--source_model_output_layout "$level" NCHW --desired_output_layout "$level" NHWC)
done
qairt-converter --onnx_skip_simplification --input_network models/image.onnx --output_path models/fp32.dlc \
    --float_bitwidth 32 "${opts[@]}"
for bits in 8 16; do
    qairt-quantizer --input_dlc models/fp32.dlc --output_dlc "models/w8a$bits.dlc" --input_list cal.txt \
        --use_per_channel_quantization --weights_bitwidth 8 --act_bitwidth "$bits" --bias_bitwidth 32 --dump_encoding_json
    context fp32 "w8a$bits"
done
for file in models/*.onnx; do
    [[ $file != models/image.onnx ]] || continue
    graph=$(basename "$file" .onnx)
    qairt-converter --onnx_skip_simplification -i "$file" -o "models/$graph.dlc" --float_bitwidth 16
    context "$graph" "$graph"
done
