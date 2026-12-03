#!/usr/bin/env bash
# Compare equal argument-category CE weights with a frozen same-seed control.
set -euo pipefail
seed=${1:?seed}; fit=${2:?fit directory}; control=${3:?control export}; out=${4:?new output directory}
# Optional fifth argument: matched equal-weight export for the one-coefficient bridge.
name=equal; synth_weight=1; copy_weight=1; flags=(); arms=("$control" "$out/equal")
if [[ $# == 5 ]]; then
    name=bridge; copy_weight=0.96
    arms=("$out/bridge" "$control" "$5")  # both conditional contrasts paired against bridge
elif [[ $# == 6 ]]; then
    # Fifth and sixth arguments are prior equal and bridge exports.
    name=corner; synth_weight=1.24
    arms=("$control" "$out/corner" "$6" "$5"); flags=(--argument-weight-interaction)
elif [[ $# != 4 ]]; then
    exit 2
fi
mkdir "$out"
root=$(cd "$(dirname "$0")/.." && pwd)
code=$root/ink12-block6-probe
checks=$root/ink12-narrow-residual-60m/checks
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES='' NANOTB_TRAIN_SECONDS=8400 PYTHONDONTWRITEBYTECODE=1
python -u "$code/train.py" --data "$fit" --out "$out/$name" --seed "$seed" --max_steps 96 \
    --seq_len 256 --batch 2 --hidden 112 --mlp_dim 336 --heads 4 --kv_heads 2 --head_dim 32 \
    --d_rel 8 --rel_extent 32 --sliding_window 32 --target_vocab 2048 --tok_fit_docs 24 \
    --tok_fit_max_mb 1 --holdout_docs 4 --compile 0 --swa_k 0 --log_every 8 --attn_res_block 3 \
    --step_wall_cap 8400 --w_args_synth "$synth_weight" --w_args_copy "$copy_weight" > "$out/$name.log" 2>&1
python -I "$checks/verify_group96.py" --groups 3 3 --width 112 "$control" "$out/$name"
if [[ $# -ge 5 ]]; then
    python -I "$checks/verify_group96.py" --groups 3 3 --width 112 "$5" "$out/$name"
fi
if [[ $# == 6 ]]; then
    python -I "$checks/verify_group96.py" --groups 3 3 --width 112 "$6" "$out/$name"
fi
for panel in original transfer; do
    skip=()
    if [[ $panel == transfer ]]; then
        skip=(--skip-middle-sha256 0e3ec55b00e5c4de4eee4fa15379ba077ef188ffb62cbb86e3cf3b84f0628420)
    fi
    python -I "$checks/eval_head_width_panel.py" --code "$code" --fit "$fit" --fresh-middle \
        "${skip[@]}" "${flags[@]}" --out "$out/$panel.json" "${arms[@]}"
done
