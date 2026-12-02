#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_DEVICE_MAX_CONNECTIONS=1

NGPU=$(python3 -c "import torch; print(torch.cuda.device_count() if torch.cuda.is_available() else 0)")
if [ "$NGPU" -gt 1 ]; then
  exec python3 -m torch.distributed.run --nproc_per_node="$NGPU" --master_addr=127.0.0.1 --master_port=29501 "$HERE/train.py" \
    --data "$1" --out "$2" \
    --ensemble 3 \
    --layers 24 --hidden 1024 --mlp_dim 3072 \
    --heads 16 --kv_heads 16 --gate_groups 2 --head_dim 64 --rope_dim 32 \
    --lr_mult 0.85 \
    --window_schedule "1024,2048,4096,8192,2048,-1,1024,2048,4096,8192,2048,-1,1024,2048,4096,8192,2048,-1,1024,2048,4096,8192,2048,-1" \
    --m1_layers 16 --m1_mlp_dim 4096 --m1_lr_mult 0.90 \
    --m1_window_schedule "1024,2048,4096,-1,1024,2048,8192,-1" \
    --m1_seed_delta 1337 --m1_frac 0.310 \
    --m2_arch inkling_2_mini --m2_layers 24 --m2_hidden 1024 --m2_mlp_dim 3072 \
    --m2_heads 16 --m2_kv_heads 4 --m2_head_dim 64 --m2_num_passes 1 \
    --m2_attn_res_block 6 --m2_core_start 6 --m2_core_end 24 --m2_checkpoint_loop 1 \
    --m2_lr_mult 0.90 --m2_seed_delta 2777 --m2_frac 0.345 \
    --batch 8 --seq_len 32768 --prog_3stage 1 --stage3_double_batch 0 \
    --stage1_end 0.16 --stage2_end 0.65 \
    --warmup_steps 30 --lr_sched wsd --wsd_decay 0.78 --min_lr_frac 0.015 \
    --mom_cooldown 1 --adamc 1 \
    --crit_batch_exp 0.35 --sde_ramp_steps 32 --horizon_b2 1 \
    --sampler_mode tmsars --win_mode golden_part --stratify_shards 16 --one_win_per_sess 1 \
    --tmsars_res0_rel 0.80 --tmsars_res1_dup_rel 0.90 --tmsars_dup_rel 0.35 \
    --tmsars_repo_alpha 0.25 --tmsars_bottleneck_cap 0.92 --tmsars_ctx_warmup 4096 \
    --tmsars_cooldown_frac 0.78 --tmsars_cooldown_res0 0.02 --tmsars_cooldown_scale 0.58 \
    --holdout_res1_only 1 --sub10_repo_filter 0 \
    --use_extra 1 --extra_excl_nonsub10 0 --extra_mask_empty_args 1 \
    --extra_subsets "b4,b1,b3,a,c11,c8,c12" --extra_s3_subsets "b4,b1,b3,a" \
    --extra_tier_weights "b4:2.6,b1:2.2,b3:1.8,a:1.5,c11:1.4,c8:1.2,c12:1.2" \
    --extra_sub_strides "b4:3,b1:9,b3:1,a:1,c11:4,c8:2,c12:2" \
    --extra_oh_norm 1 --extra_max_toks_per_sub 320000000 --extra_flush_toks 30000000 \
    --extra_frac_s2 0.65 --extra_frac_s3 0.22 --extra_frac_s4 0.00 \
    --extra_phase2_frac 0.04 --extra_phase3_frac 0.58 --extra_phase4_frac 0.78 \
    --target_vocab 32768 --tok_fit_docs 2800 --tok_fit_max_mb 48.0 --retok_max_s 135.0 \
    --sys_macro_k 4 \
    --w_args 1.00 --w_args_synth 1.24 --w_args_copy 0.96 --w_copy_src 0.42 \
    --w_tc_shell 0.36 --w_reply 0.28 --w_think 0.20 --w_user 0.28 --w_sys 0.04 --w_tool 0.11 \
    --anneal_start 0.65 --anneal_min 0.15 \
    --beta_conj_max 0.10 --mtp2_weight 0.12 --mtp3_weight 0.06 --mtp_cap 3072 \
    --emb_drop 0.02 --head_drop 0.02 --emb_wd 0.02 \
    --surface_emb 1 --use_surf_head 1 --head_row_eq 0.15 \
    --temp_cal 1 --swa_k 64 --swa_start 0.84 --swa_tail_start 0.92 \
    --pema_k 80 --pema_start 0.78 --pema_gamma 4.50 \
    --holdout_docs 96 --post_reserve_s 55.0 \
    --smem_ce 1 --ce_chunk 16384 --target_train_wall 21300.0 \
    "${@:3}"
else
  exec python3 "$HERE/train.py" --data "$1" --out "$2" "${@:3}"
fi
