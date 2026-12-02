#!/bin/sh
set -eu
base=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
run=$(mktemp -d /tmp/canon-run.XXXXXXXX)
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TMPDIR="$run" TRITON_CACHE_DIR="$run/triton" TORCHINDUCTOR_CACHE_DIR="$run/inductor" TORCH_EXTENSIONS_DIR="$run/ext"
cpus=$(python -IS -c 'import os; print(*sorted(os.sched_getaffinity(0))[:2])'); set -- $cpus
[ "$#" -eq 2 ]; echo "Results directory: $run"
taskset -c "$1" python -IB "$base/run.py" 101 "$run/seed101.json" >"$run/101.log" 2>&1 & p1=$!
taskset -c "$2" python -IB "$base/run.py" 202 "$run/seed202.json" >"$run/202.log" 2>&1 & p2=$!
rc=0; wait "$p1" || rc=1; wait "$p2" || rc=1
if [ "$rc" -ne 0 ]; then cat "$run/101.log" "$run/202.log" >&2; exit "$rc"; fi
taskset -c "$1" python -IB "$base/summarize.py" "$run/seed101.json" "$run/seed202.json" > "$run/summary.json"
cat "$run/summary.json"
