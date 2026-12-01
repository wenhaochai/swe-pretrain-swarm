#!/bin/sh
set -eu
cd /
exec timeout -k 1s 479s taskset -c 0 env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -B -I -u /tmp/sr51/attention-transfer-97-112/pilot.py /workspace/fast-surface /data/train/sessions.jsonl.gz
