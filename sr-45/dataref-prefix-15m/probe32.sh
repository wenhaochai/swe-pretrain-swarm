#!/usr/bin/env bash
set -euo pipefail
x=$(cd "$(dirname "$0")" && pwd); r=${1:?fresh result dir}; fit=${2:?fit dir}; panel=${3:?eval_head_width_panel.py}
mkdir "$r"; python -I "$x/local_fit.py" "$r/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 NANOTB_TRAIN_SECONDS=8400
for a in control partial; do
    python -I -u "$r/src/$a/train.py" --data "$fit" --out "$r/$a" --seed "${4:-7}" --max_steps 32 \
        --seq_len 256 --batch 2 --hidden 112 --mlp_dim 336 --heads 4 --kv_heads 2 --head_dim 32 \
        --d_rel 8 --rel_extent 32 --sliding_window 32 --target_vocab 2048 --tok_fit_docs 24 \
        --tok_fit_max_mb 1 --holdout_docs 4 --compile 0 --log_every 4 > "$r/$a.log" 2>&1
done
python -I "$x/verify_local_fit.py" "$r" | tee "$r/exposure.json"
for p in original transfer; do
    skip=(); if [[ $p == transfer ]]; then skip=(--skip-middle-sha256 "$(python -I -c 'import sys,json; print(json.load(open(sys.argv[1]))["panel_sha256"])' "$r/original.json")"); fi
    python -I "$panel" --code "$r/src/control" --fit "$fit" --out "$r/$p.json" --fresh-middle "${skip[@]}" "$r/control" "$r/partial"
done
