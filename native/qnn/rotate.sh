# Run on the board inside the private staging directory.
set -eu
ulimit -c 0
base=$PWD
libs="/vendor/dsp/cdsp;/vendor/dsp/cdsp1;/usr/share/fastrpc;/usr/lib/rfsa/adsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp"
launch() (
    if [ "$1" = tilelang ]; then
        export LD_LIBRARY_PATH=$base
        paths="$base/model;$base;$libs"
        set -- ./model/sd-arm "$2"
    else
        cd "qnn/$1"
        export LD_LIBRARY_PATH="$PWD:$base/qnn/common"
        paths="$PWD;$base/qnn/common;$libs"
        set -- ./runner "$2"
    fi
    export ADSP_LIBRARY_PATH="$paths" CDSP_LIBRARY_PATH="$paths" CDSP1_LIBRARY_PATH="$paths"
    exec "$@"
)
if [ "$1" = custom-check ]; then
    launch custom check
    exit
fi
mkdir results
index=0
for variant in tilelang custom stock  stock custom tilelang  custom stock tilelang \
               tilelang stock custom  stock tilelang custom  custom tilelang stock; do
    run=results/$variant-$((index/3+1))
    mkdir "$run"
    echo "$variant" > "$run/variant"
    echo "Starting $run"
    launch "$variant" 16 > "$run/log" || { cat "$run/log"; exit 1; }
    if [ "$variant" = tilelang ]; then file=outputs.raw; else file=qnn/$variant/outputs.raw; fi
    mv "$file" "$run/outputs.raw"
    sha256sum "$run/outputs.raw"
    if [ "$index" -ge 3 ]; then cmp "$run/outputs.raw" "results/$variant-1/outputs.raw"; fi
    index=$((index+1))
done
