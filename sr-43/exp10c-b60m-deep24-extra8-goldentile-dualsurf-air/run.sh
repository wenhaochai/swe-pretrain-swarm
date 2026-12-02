#!/usr/bin/env bash
set -euo pipefail

DATA="${1:?usage: run.sh <data_dir> <out_dir>}"
OUT="${2:?usage: run.sh <data_dir> <out_dir>}"
HERE="$(cd "$(dirname "$0")" && pwd)"

NPROC="${NPROC:-$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')}"

exec python3 -m torch.distributed.run --nproc_per_node="${NPROC}" --master_addr=127.0.0.1 --master_port=29501 "${HERE}/train.py" \
  --data "${DATA}" \
  --out "${OUT}" \
  --sub10_repo_filter 0 \
  --extra_excl_nonsub10 0 \
  --holdout_docs 64 \
  --layers 24 \
  --hidden 1024 \
  --mlp_dim 2560 \
  --heads 16 \
  --kv_heads 16 \
  --head_dim 64 \
  --rope_dim 32 \
  --lr_mult 0.85 \
  --window_schedule "1024,2048,4096,-1,1024,2048,8192,-1" \
  --batch 8 \
  --seq_len 32768 \
  --stage3_double_batch 0 \
  --max_steps 0 \
  --lr_sched wsd \
  --wsd_decay 0.78 \
  --adamc 1 \
  --emb_wd 0.02 \
  --emb_drop 0.02 \
  --head_drop 0.02 \
  --sampler_mode tmsars \
  --win_mode golden_part \
  --tmsars_cooldown_frac 0.78 \
  --tmsars_cooldown_res0 0.02 \
  --tmsars_cooldown_scale 0.58 \
  --use_extra 1 \
  --extra_subsets "b4,b1,b3,a" \
  --extra_s3_subsets "b4,b1" \
  --extra_tier_weights "b4:2.6,b1:2.2,b3:1.8,a:1.6" \
  --extra_sub_strides "b4:5,b1:9,b3:1,a:1" \
  --extra_oh_norm 1 \
  --extra_max_toks_per_sub 260000000 \
  --extra_flush_toks 20000000 \
  --extra_frac_s2 0.58 \
  --extra_frac_s3 0.20 \
  --extra_frac_s4 0.00 \
  --extra_phase2_frac 0.04 \
  --extra_phase3_frac 0.58 \
  --extra_phase4_frac 0.78 \
  --surface_emb 1 \
  --use_surf_head 1 \
  --head_row_eq 0.15 \
  --sys_macro_k 4 \
  --temp_cal 1 \
  --swa_k 64 \
  --swa_start 0.80 \
  --swa_tail_start 0.90 \
  --pema_k 96 \
  --pema_start 0.30 \
  --pema_gamma 6.94 \
  --target_train_wall 3488.0 \
  --post_reserve_s 18.0 \
  --ensemble 1 \
  "${@:3}"
