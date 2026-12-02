#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OMP_WAIT_POLICY=PASSIVE
# OUT must not exist; the log belongs outside it. CPU 0 is reserved for native-extra.
# The sandbox shell already runs at nice 10; nice -n is *relative*.
current=$(awk '{print $19}' /proc/$$/stat)
if (( current > 15 )); then echo 'Cannot set nice 10/15' >&2; exit 1; fi
if (( current <= 10 )); then target=10; else target=15; fi
exec nice -n "$((target-current))" taskset -c "${2:-41}" python -IBu "$here/run.py" "${1:?new output directory}"
