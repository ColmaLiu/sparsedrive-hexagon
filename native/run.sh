# Sourced by board.sh or phone.sh. Use a private directory per invocation.
out=${1:?pass the export directory}
result=${2:?pass a new result directory}
frames=${3:-16}
variant=${4:-tilelang}
[[ $(cat "$out/arch") == "$arch" ]] || { echo "Expected a $target export" >&2; exit 1; }
[[ $frames =~ ^[1-9][0-9]?$ && $frames -le 81 ]] || { echo "Expected 1 to 81 frames" >&2; exit 1; }
stage=$out/stage
inputs=()
for ((i=0; i<frames; ++i)); do
    printf -v name 'inputs/frame%03d.bin' "$i"
    [[ -s $stage/$name ]] || { echo "Missing $name" >&2; exit 1; }
    inputs+=("$name")
done
case "$variant" in
    tilelang)
        files=(model)
        command="./model/sd-arm $frames"
        ;;
    stock|custom)
        [[ $target == board ]] || { echo "QNN clients need two board cDSPs" >&2; exit 1; }
        files=(qnn/common "qnn/$variant")
        command="cd qnn/$variant && ./runner $frames"
        ;;
    *) echo "Expected tilelang, stock or custom" >&2; exit 1 ;;
esac

remote() { "${connection[@]}" "$1"; }
mkdir "$result"
head -n "$frames" "$stage/inputs/tokens" > "$result/tokens"
echo "$variant" > "$result/variant"
echo "$arch" > "$result/arch"
base=/data/local/tmp/sparsedrive
dir=$(remote "mkdir -p $base && mktemp -d $base/run.XXXXXXXX")
[[ $dir =~ ^/data/local/tmp/sparsedrive/run\.[A-Za-z0-9]{8}$ ]] || exit 1
trap 'remote "rm -rf $dir"' EXIT
tar -C "$stage" -cf - "${files[@]}" "${inputs[@]}" | remote "cd $dir && tar xf -"
libs="$dir;/vendor/dsp/cdsp;/vendor/dsp/cdsp1;/usr/share/fastrpc;/usr/lib/rfsa/adsp;/vendor/lib/rfsa/adsp;/system/lib/rfsa/adsp"
if [[ $variant != tilelang ]]; then
    dirlib=$dir/qnn/$variant
    libs="$dirlib;$dir/qnn/common;$libs"
    ld="$dirlib:$dir/qnn/common"
else
    dirlib=$dir
    ld=$dir
    libs="$dir/model;$libs"
fi
echo "Running $variant on $target for $frames frames"
remote "cd $dir && export TMPDIR=$dir LD_LIBRARY_PATH=$ld ADSP_LIBRARY_PATH='$libs' CDSP_LIBRARY_PATH='$libs' CDSP1_LIBRARY_PATH='$libs' && $command" | tee "$result/log"
remote "cat $dirlib/outputs.raw" > "$result/outputs.raw"
