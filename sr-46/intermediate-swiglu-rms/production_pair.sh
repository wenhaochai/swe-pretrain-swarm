#!/bin/bash
set -euo pipefail
base=$1; arm=$2; data=$3; out=$4
for seed in 0 1; do
 for label in base arm; do
    recipe=${!label}
    taskset -c 0-3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 python -IB "$recipe/train.py" --data "$data" --out "$out/$seed-$label" --seed "$seed" --hidden 64 --layers 4 --inter 160 --seq_len 256 --heads 4 --kv_heads 2 --head_dim 16 --target_vocab 1024 --batch 2 --max_steps 256 --val_docs 0 --dir_pmi_rank 16 --dir_pmi_pairs 131072 --tok_fit_docs 16 --mtp_cap 128 --ctx_warmup 16 --orphan_prefix 32 --sliding_window_size 64 --full_attn_every 2 --warmup_steps 12 --curve_every_steps 0 > "$out/$seed-$label.log" 2>&1
 done
done
