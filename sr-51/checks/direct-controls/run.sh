#!/bin/sh
set -eu
cd /
d=/tmp/sr51/direct-controls-177-192
exec timeout -k 1s 479s taskset -c 0 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false sh -ec 'for s in 17 29; do TRUNK_SEED=$s python -B -I -u "$0/pilot.py" /workspace/fast-surface /data/train/sessions.jsonl.gz > "$0/seed$s.log" 2>&1; done; python -B -I "$0/paired.py" "$0" > "$0/paired.log"' "$d"
