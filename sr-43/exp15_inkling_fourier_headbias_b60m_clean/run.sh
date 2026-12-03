#!/usr/bin/env bash
set -euo pipefail

DATA="${1:?usage: run.sh <data_dir> <out_dir>}"
OUT="${2:?usage: run.sh <data_dir> <out_dir>}"
HERE="$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1

NPROC="${NPROC:-$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')}"

exec python3 -m torch.distributed.run --nproc_per_node="${NPROC}" --master_addr=127.0.0.1 --master_port=29501 "${HERE}/train.py" \
  --data "${DATA}" \
  --out "${OUT}" \
  --sub10_repo_filter 0 \
  --extra_excl_nonsub10 0 \
  --extra_mask_empty_args 1 \
  --holdout_docs 64 \
  --arch inkling_2_mini \
  --layers 12 \
  --hidden 1024 \
  --mlp_dim 3072 \
  --heads 16 \
  --kv_heads 4 \
  --head_dim 64 \
  --num_passes 1 \
  --attn_res_block 3 \
  --core_start 3 \
  --core_end 9 \
  --checkpoint_loop 0 \
  --sliding_window 1024 \
  --attn_mode fourier \
  --fourier_near 64 \
  --fourier_nfreq 32 \
  --lexmix_mode boundary8 \
  --lexmix_gate_dim 32 \
  --lexmix_gate_bias -1.5 \
  --lr_mult 1.00 \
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
  --extra_subsets "b4,b1,b3,a,c11,c8,c12" \
  --extra_s3_subsets "b4,b1,b3,a,c11,c8,c12" \
  --extra_tier_weights "b4:2.6,b1:2.2,b3:1.8,a:1.5,c11:1.4,c8:1.2,c12:1.2" \
  --extra_sub_strides "b4:3,b1:9,b3:3,a:5,c11:8,c8:4,c12:10" \
  --extra_oh_norm 1 \
  --extra_max_toks_per_sub 240000000 \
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
  --use_head_bias 1 \
  --head_bias_mass 8.0 \
  --sys_macro_k 4 \
  --temp_cal 1 \
  --swa_k 64 \
  --swa_start 0.84 \
  --swa_tail_start 0.92 \
  --pema_k 64 \
  --pema_start 0.78 \
  --pema_gamma 4.50 \
  --target_train_wall 3450.0 \
  --post_reserve_s 35.0 \
  --ensemble 1 \
  "${@:3}"
