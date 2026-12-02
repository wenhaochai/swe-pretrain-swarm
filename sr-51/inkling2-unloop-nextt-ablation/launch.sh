#!/bin/bash
# OUT must be fresh. Optional preceding process may only be the old scale study.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fixture=${1:?fixture}; panel=${2:?legacy panel}; out=${3:?new output directory}; old=${4:-}
mkdir -p "$out"
exec 9>"$out/.lock"
flock -n 9 || { echo 'Another launcher owns this output' >&2; exit 1; }
if [[ -e "$out/started" || -e "$out/0.json" || -e "$out/1.json" ]]; then
    echo 'Refusing to overwrite a previous run' >&2; exit 1
fi
if [[ -n "$old" && -r /proc/$old/stat ]]; then
    [[ $old =~ ^[0-9]+$ ]] && grep -zaFq '/inkling2-muonh-scales/reproduce.py' "/proc/$old/cmdline" || exit 2
    identity=$(awk '{print $22}' "/proc/$old/stat")
    echo "Waiting for scale study PID $old to exit; no workers started"
    while [[ -r /proc/$old/stat ]] && awk -v id="$identity" '$3!="Z" && $22==id {found=1} END{exit !found}' "/proc/$old/stat"; do sleep 10; done
fi
date -u > "$out/started"
exec env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -IBu "$here/reproduce.py" "$fixture" "$panel" "$out"
