#!/usr/bin/env bash
set -euo pipefail

DATA="${1:?usage: run.sh <data_dir> <out_dir>}"
OUT="${2:?usage: run.sh <data_dir> <out_dir>}"
HERE="$(cd "$(dirname "$0")" && pwd)"

NPROC="${NPROC:-$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')}"
USE_EXTRA="1"

exec torchrun --standalone --nproc_per_node="${NPROC}" "${HERE}/train.py" \
  --data "${DATA}" \
  --out "${OUT}" \
  --sub10_repo_filter 1 \
  --holdout_docs 24 \
  --layers 12 \
  --hidden 1024 \
  --mlp_dim 2048 \
  --heads 16 \
  --kv_heads 16 \
  --head_dim 64 \
  --rope_dim 32 \
  --window_schedule "1024,2048,4096,8192,2048,-1,1024,2048,4096,8192,2048,-1" \
  --batch 8 \
  --seq_len 32768 \
  --stage3_double_batch 0 \
  --max_steps 2880 \
  --sampler_mode tmsars \
  --win_mode adaptive_jitter \
  --use_extra "${USE_EXTRA}" \
  --extra_subsets "a,b1,b4,b3" \
  --extra_s3_subsets "a" \
  --extra_frac_s2 0.85 \
  --extra_frac_s3 0.60 \
  --extra_phase2_frac 0.16 \
  --extra_phase3_frac 0.72 \
  --extra_max_toks_per_sub 200000000 \
  --extra_flush_toks 30000000 \
  --surface_emb 1 \
  --sys_macro_k 4 \
  --temp_cal 1 \
  --swa_k 48 \
  --swa_start 0.68 \
  --swa_tail_start 0.84 \
  --emb_drop 0.03 \
  --head_drop 0.03 \
  --emb_wd 0.0 \
  --target_train_wall 885.0 \
  --post_reserve_s 45.0 \
  --ensemble 1 \
  --hybrid_dyn_eval 0 \
  --use_pointer 0 \
  --use_copy_mixer 0 \
  --dyn_eval 0
