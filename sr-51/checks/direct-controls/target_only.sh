#!/bin/sh
set -eu
cd /
d=/tmp/sr51/direct-controls-177-192
exec timeout -k 1s 115s taskset -c 0 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false TRUNK_SEED=17 python -B -I -u "$d/target_only.py" /workspace/fast-surface /data/train/sessions.jsonl.gz > "$d/target_only.log" 2>&1
