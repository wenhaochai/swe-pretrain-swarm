#!/bin/sh
# Usage: sh run.sh ABS_SOURCE_DIR ABS_TRAIN_SESSIONS_GZ ABS_PRIOR_16_GZ ABS_PRIOR_LOG
# Standard output is scalar metrics only; no model, tokenizer or dataset is saved.
set -eu
[ "$#" -eq 4 ] || exit 2
script=$(dirname "$(realpath "$0")")/replicate.py
cd /
exec timeout -k 1s 479s taskset -c 0 env CUDA_VISIBLE_DEVICES='' \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 \
  TOKENIZERS_PARALLELISM=false python -I -u "$script" "$@"
