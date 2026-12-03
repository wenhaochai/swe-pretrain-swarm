#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
: "${PAIR_BASE:?Set PAIR_BASE to canon-replication from sr-48/inkling2-unloop24-60m at e147efe9}"
export PAIR_BASE
run=$(mktemp -d "${TMPDIR:-/tmp}/confirm-flat-posscale.XXXXXXXX")
chmod 755 "$run"
printf 'Results: %s\n' "$run"
export JE_ARROW_MALLOC_CONF=background_thread:false MALLOC_CONF=background_thread:false TORCH_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' NANOTB_CPU_BF16_TEST=0 NANOTB_ROOT=/task OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
(cd "$PAIR_BASE" && sha256sum -c "$here/base.sha256" >/dev/null)
cp "$here/run.py" "$here/summarize.py" "$run/"
python -ISB "$here/apply.py" "$PAIR_BASE/source/model.py" "$here/model.py.patch" "$run/model.py"
start=$(date +%s)
set -- $(python -IS -c 'import os; print(*sorted(os.sched_getaffinity(0))[:2])'); [ "$#" -eq 2 ]
worker() (
    d="$run/work$1"; mkdir "$d"
    export HOME="$d" TMPDIR="$d" XDG_CACHE_HOME="$d/cache" TIKTOKEN_CACHE_DIR="$d/tiktoken" TORCH_HOME="$d/torch" TRITON_CACHE_DIR="$d/triton" TORCHINDUCTOR_CACHE_DIR="$d/inductor" TORCH_EXTENSIONS_DIR="$d/extensions" MPLCONFIGDIR="$d/mpl"
    exec taskset -c "$2" python -IB "$run/run.py" "$1" "$run/seed$1.json"
)
worker 707 "$1" >"$run/707.log" 2>&1 & a=$!
worker 808 "$2" >"$run/808.log" 2>&1 & b=$!
rc=0; wait "$a" || rc=1; wait "$b" || rc=1
if [ "$rc" != 0 ]; then cat "$run/707.log" "$run/808.log" >&2; exit 1; fi
taskset -c "$1" python -IB "$run/summarize.py" "$run/seed707.json" "$run/seed808.json" > "$run/summary.json"
echo "$(($(date +%s)-start))" > "$run/pair_wall_seconds.txt"
cat "$run/summary.json"
