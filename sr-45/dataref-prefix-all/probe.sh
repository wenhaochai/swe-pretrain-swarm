#!/usr/bin/env bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd); r=${1:?output}; old=${2:?previous fit root}; seed=${3:?seed}; fit=${4:?input}; panel=${5:?scorer}
mkdir "$r"; python -I "$x/build_local.py" "$r/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 NANOTB_TRAIN_SECONDS=8400
python -I -u "$r/src/partial/train.py" --data "$fit" --out "$r/all" --seed "$seed" --max_steps 32 \
    --seq_len 256 --batch 2 --hidden 112 --mlp_dim 336 --heads 4 --kv_heads 2 --head_dim 32 \
    --d_rel 8 --rel_extent 32 --sliding_window 32 --target_vocab 2048 --tok_fit_docs 24 \
    --tok_fit_max_mb 1 --holdout_docs 4 --compile 0 --log_every 4 > "$r/all.log" 2>&1
python -I "$x/verify.py" fit "$old" "$r" | tee "$r/exposure.json"
for p in original transfer; do
    skip=(); if [[ $p == transfer ]]; then skip=(--skip-middle-sha256 0e3ec55b00e5c4de4eee4fa15379ba077ef188ffb62cbb86e3cf3b84f0628420); fi
    python -I "$panel" --code "$r/src/control" --fit "$fit" --out "$r/$p.json" --fresh-middle "${skip[@]}" "$r/all" "$old/control" "$old/partial"
done
python -I "$x/verify.py" panels "$old" "$r"
