#!/usr/bin/env bash
set -euo pipefail
seed=${1:?seed}; fit=${2:?fit dir}; control=${3:?matched raw control}; out=${4:?fresh output}; previous=${5:?previous reports}
mkdir "$out"
exp=$(cd "$(dirname "$0")" && pwd); checks=$exp/../ink12-narrow-residual-60m/checks
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES='' NANOTB_TRAIN_SECONDS=8400 PYTHONDONTWRITEBYTECODE=1
python -I -u "$exp/train.py" --data "$fit" --out "$out/selected" --seed "$seed" --max_steps 96 \
    --seq_len 256 --batch 2 --hidden 112 --mlp_dim 336 --heads 4 --kv_heads 2 --head_dim 32 \
    --d_rel 8 --rel_extent 32 --sliding_window 32 --target_vocab 2048 --tok_fit_docs 24 \
    --tok_fit_max_mb 1 --holdout_docs 4 --compile 0 --swa_k 8 --swa_start 0.8 --log_every 8 --attn_res_block 3 \
    --step_wall_cap 8400 > "$out/selected.log" 2>&1
python -I "$checks/verify_group96.py" --groups 3 3 "$control" "$out/selected"
python -I "$exp/verify.py" "$out" "$control"
for panel in original transfer; do
    skip=(); if [[ $panel == transfer ]]; then skip=(--skip-middle-sha256 0e3ec55b00e5c4de4eee4fa15379ba077ef188ffb62cbb86e3cf3b84f0628420); fi
    python -I "$checks/eval_head_width_panel.py" --code "$exp/../ink12-block6-probe" --fit "$fit" --fresh-middle "${skip[@]}" --out "$out/$panel.json" "$out/raw" "$out/plain" "$out/norm"
done
python -I "$exp/verify.py" "$out" "$control" "$previous"
