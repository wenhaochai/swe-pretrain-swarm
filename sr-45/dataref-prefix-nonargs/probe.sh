#!/usr/bin/env bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd); r=${1:?output}; old=${2:?previous fit root}; seed=${3:?seed}; fit=${4:?input}; panel=${5:?scorer}
full=${6:?all-label fit root}; mkdir "$r"; python -I "$x/build_local.py" "$r/src" "$panel"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 NANOTB_TRAIN_SECONDS=8400
python -I -u "$r/src/partial/train.py" --data "$fit" --out "$r/nonargs" --seed "$seed" --max_steps 32 \
    --seq_len 256 --batch 2 --hidden 112 --mlp_dim 336 --heads 4 --kv_heads 2 --head_dim 32 \
    --d_rel 8 --rel_extent 32 --sliding_window 32 --target_vocab 2048 --tok_fit_docs 24 \
    --tok_fit_max_mb 1 --holdout_docs 4 --compile 0 --log_every 4 > "$r/nonargs.log" 2>&1
python -I "$x/check.py" fit "$old" "$full" "$r"
for p in original transfer; do
    skip=(); if [[ $p == transfer ]]; then skip=(--skip-middle-sha256 0e3ec55b00e5c4de4eee4fa15379ba077ef188ffb62cbb86e3cf3b84f0628420); fi
    python -I "$r/src/panel.py" --code "$r/src/control" --fit "$fit" --out "$r/$p.json" --fresh-middle "${skip[@]}" "$old/control" "$old/partial" "$r/nonargs" "$full/all"
done
python -I "$x/check.py" panels "$old" "$full" "$r"
