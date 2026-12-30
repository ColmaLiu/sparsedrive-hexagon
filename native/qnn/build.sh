#!/usr/bin/env bash
# Build board clients from the checkpoint, prepared encoder and training views.
set -euo pipefail
src=$(realpath "$(dirname "$0")")
checkpoint=$(realpath "${1:?pass the stage-2 checkpoint}")
data=$(realpath "${2:?pass the prepared data directory}")
out=$(realpath "${3:?pass the native export directory}")
[[ $(cat "$out/arch") = v73 ]] || { echo "Expected a v73 export" >&2; exit 1; }
case ${4:-all} in
    stock) stock=stock; custom= ;;
    custom) stock=; custom=custom ;;
    all) stock=stock; custom=custom ;;
    *) echo "Expected stock, custom or all" >&2; exit 1 ;;
esac
sdk=${QNN_SDK_ROOT:?set QNN_SDK_ROOT}
torch=${TORCH_PYTHON:-python}
export PYTHONPATH="$src/../..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1 MALLOC_ARENA_MAX=2
stage=$out/stage/qnn
work=$(mktemp -d "$out/qnn.XXXXXXXX")
trap 'rm -rf "$work"' EXIT
cd "$work"
mkdir -p models weights cal bins common
cp "$sdk/lib/aarch64-oe-linux-gcc11.2/"libQnn{System,Htp,HtpV73Stub}.so \
    "$sdk/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so" common/
arm=(aarch64-linux-gnu-g++ -O3 -march=armv8.2-a+fp16+dotprod+crc -fno-finite-math-only
    -std=c++17 -fno-exceptions -fno-rtti -I"$sdk/include/QNN" "$src/runner.cc")
if [[ $stock ]]; then
    mkdir stock
    "${arm[@]}" -pthread -ldl -lm -o stock/runner
fi
if [[ $custom ]]; then
    mkdir custom
    hx=${HEXAGON_SDK_ROOT:?set HEXAGON_SDK_ROOT}
    tools="$hx/tools/HEXAGON_Tools/19.0.07/Tools/bin"
    rpc=${TILELANG_HEXAGON_LINUX_RPC_LIB_DIR:?point to the board FastRPC libraries}
    op="$src/custom"
    inc=(-I. -I"$hx/incs" -I"$hx/incs/stddef" -I"$hx/ipc/fastrpc/incs")
    "$hx/ipc/fastrpc/qaic/bin/qaic" -mdll -o . "${inc[@]}" "$op/preload.idl"
    aarch64-linux-gnu-gcc -std=gnu11 -O2 "${inc[@]}" -fPIC -c preload_stub.c
    "${arm[@]}" -DCUSTOM "${inc[@]}" preload_stub.o -L"$rpc" -Wl,-rpath-link,"$rpc" \
        -l:libcdsprpc.so -pthread -ldl -lm -o custom/runner
    "$tools/hexagon-clang" -mv73 -G0 -shared -O2 -fPIC -ffunction-sections -fdata-sections \
        -std=gnu11 "${inc[@]}" -D__QAIC_USE_MEMHEAP -D__QDSP6__ -Wl,-soname,libpreload_skel.so \
        preload_skel.c "$op/preload.c" -o custom/libpreload_skel.so
    hvx=(-O3 -std=c++17 -mv73 -mhvx -mhvx-length=128B -mhvx-ieee-fp)
    "$tools/hexagon-clang++" "${hvx[@]}" -mhmx -fno-exceptions -fno-rtti -fPIC -G0 \
        -DPREPARE_DISABLED -DUSE_OS_QURT -I"$sdk/include/QNN" -c "$op/package.cc"
    "$tools/hexagon-clang" -mv73 -G0 -shared -fPIC -Wl,-soname,libSparseDrive.so \
        package.o -lc -o custom/libSparseDrive.so
    python "$op/crc.py" custom/lib*.so
    "$tools/hexagon-clang++" "${hvx[@]}" "$op/sim.cc" -o sim
    g++ -O2 -std=c++17 -shared -fPIC -I"$sdk/include/QNN" "$op/package.cc" -o libMapHost.so
    g++ -O1 -std=c++17 -I"$sdk/include/QNN" "$op/prepare.cc" -o prepare -L"$sdk/lib/x86_64-linux-clang" -lQnnHtp
fi

context() {
    local name=$1 folder=$2
    cat > htp.json <<JSON
{"graphs":[{"graph_names":["$name"],"vtcm_mb":8,"hvx_threads":4,"O":3}],
 "devices":[{"device_id":0,"dsp_arch":"v73","pd_session":"unsigned","soc_id":52}]}
JSON
    echo '{"backend_extensions":{"shared_library_path":"libQnnHtpNetRunExtensions.so","config_file_path":"htp.json"}}' > config.json
    qnn-context-binary-generator --backend libQnnHtp.so --model libQnnModelDlc.so \
        --dlc_path "$name.dlc" --output_dir "$folder" --binary_file "$name" \
        --config_file config.json --input_output_tensor_mem_type memhandle
    rm "$name.dlc"
}

python "$src/image.py" "$data"
opts=(--source_model_input_layout rgb NCHW --desired_input_layout rgb NHWC)
for level in p2 p3 p4 p5; do
    opts+=(--source_model_output_layout "$level" NCHW --desired_output_layout "$level" NHWC)
done
# Measure residual ranges once, then quantize with every encoding specified.
for pass in base encoder; do
    qairt-converter --onnx_skip_simplification -i models/encoder.onnx -o encoder.dlc --float_bitwidth 32 \
        --quantization_overrides "$pass.json" "${opts[@]}"
    qairt-quantizer --input_dlc encoder.dlc --output_dlc "$pass-quant.dlc" --input_list cal.txt \
        --use_per_channel_quantization --weights_bitwidth 8 --act_bitwidth 8 --bias_bitwidth 32 --dump_encoding_json
    rm encoder.dlc
    mv "$pass-quant.dlc" "$pass.dlc"
    mv "${pass}-quant_encoding.json" "${pass}_encoding.json"
    if [[ $pass = base ]]; then
        "$torch" "$src/calibrate.py" "$data"
        rm base.dlc
        head -1 cal.txt > one.txt
        mv one.txt cal.txt
    fi
done
rm models/encoder.onnx cal/*.raw
context encoder common
"$torch" "$src/weights.py" "$checkpoint" "$custom"
python "$src/heads.py" "$stock"
mv models/static.bin common/
rm models/heads.npz
for file in models/*.onnx; do
    name=$(basename "$file" .onnx)
    case $name in ego|trajectory|history|motion) folder=common ;; *) folder=stock ;; esac
    qairt-converter --onnx_skip_simplification -i "$file" -o "$name.dlc" --float_bitwidth 16
    rm "$file"
    context "$name" "$folder"
done
if [[ $custom ]]; then
    for name in check {detect,map}_{reset,recurrent}_{0,1}; do ./prepare "$name"; done
    mv bins/*.bin custom/
    mv sim "$out/qnn-sim"
fi
mkdir -p "$stage"
for dir in common $stock $custom; do
    mkdir -p "$stage/$dir"
    mv "$dir"/* "$stage/$dir/"
done
