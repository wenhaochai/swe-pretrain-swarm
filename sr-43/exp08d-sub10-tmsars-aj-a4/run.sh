#!/usr/bin/env bash
set -euo pipefail

DATA="${1:?usage: run.sh <data_dir> <out_dir>}"
OUT="${2:?usage: run.sh <data_dir> <out_dir>}"
HERE="$(cd "$(dirname "$0")" && pwd)"

NPROC="${NPROC:-$(python3 -c 'import torch; print(max(1, torch.cuda.device_count()))')}"
SAMPLER_MODE="tmsars"
WIN_MODE="adaptive_jitter"
SUB10_FILTER="1"
MAX_STEPS="2500"
TARGET_WALL="760.0"
POST_RESERVE="35.0"

exec torchrun --standalone --nproc_per_node="${NPROC}" "${HERE}/train.py" \
  --data "${DATA}" \
  --out "${OUT}" \
  --sub10_repo_filter "${SUB10_FILTER}" \
  --holdout_docs 32 \
  --sampler_mode "${SAMPLER_MODE}" \
  --win_mode "${WIN_MODE}" \
  --meta_timeout_s 300.0 \
  --w_tool 0.33 \
  --w_think 0.50 \
  --w_user 0.50 \
  --w_reply 0.50 \
  --anneal_start 0.60 \
  --anneal_min 0.15 \
  --max_steps "${MAX_STEPS}" \
  --target_train_wall "${TARGET_WALL}" \
  --post_reserve_s "${POST_RESERVE}" \
  --ensemble 1 \
  --hybrid_dyn_eval 0 \
  --use_pointer 0 \
  --use_copy_mixer 0 \
  --dyn_eval 0
