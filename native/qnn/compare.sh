# Sourced by board.sh. Stage just the small graph for the first operator check.
stage=$1/stage
result=$2
mode=$4
src=$(realpath "$(dirname "$0")/qnn")
[[ $(cat "$1/arch") == v73 ]] || { echo "Expected a v73 export" >&2; exit 1; }
mkdir "$result"
if [[ $mode == custom-check ]]; then
    # Expand the glob relative to the export, not the caller's working directory.
    files=(qnn/custom/{check.bin,runner,libSparseDrive.so,libpreload_skel.so})
    for lib in "$stage"/qnn/common/lib*.so; do files+=("qnn/common/${lib##*/}"); done
else
    [[ $3 == 16 ]] || { echo "The comparison uses 16 frames" >&2; exit 1; }
    files=(model qnn inputs/frame0{00..15}.bin)
    if [[ $mode == busy ]]; then
        aarch64-linux-gnu-gcc -O3 -pthread "$src/load.c" -o "$result/load"
        files+=(-C "$(realpath "$result")" load)
    fi
fi
base=/data/local/tmp/sparsedrive
remote() { "${connection[@]}" "$1"; }
dir=$(remote "mkdir -p $base && mktemp -d $base/run.XXXXXXXX")
[[ $dir =~ ^/data/local/tmp/sparsedrive/run\.[A-Za-z0-9]{8}$ ]] || exit 1
trap 'remote "rm -rf $dir"' EXIT
tar -C "$stage" -cf - "${files[@]}" -C "$src" rotate.sh | remote "cd $dir && tar xf -"
prefix=
if [[ $mode == busy ]]; then prefix=./load; fi
remote "cd $dir && export TMPDIR=$dir && $prefix sh rotate.sh $mode" | tee "$result/log"
if [[ $mode != custom-check ]]; then
    remote "cd $dir/results && tar cf - ." | tar xf - -C "$result"
    for run in "$result"/*/; do
        head -16 "$stage/inputs/tokens" > "$run/tokens"
        echo v73 > "$run/arch"
    done
fi
