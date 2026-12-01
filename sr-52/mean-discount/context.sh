#!/bin/bash
# Train-only CPU screen; keep all models, logs and the panel outside the recipe.
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$1; fit=$2; data=$3; panel=$4; out=$5; seed=$6
mkdir "$out"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 NANOTB_MODE=speedrun
for arm in baseline novelty mean; do
    case $arm in
        baseline) dir=$base;;
        novelty) dir=$here/../attempt-novelty/recipe;;
        mean) dir=$here/recipe;;
    esac
    python3 -I "$dir/train.py" --data "$fit" --out "$out/$arm" --seed "$seed" \
        --seq_len 1024 --batch 1 --prog_3stage 0 --layers 2 --heads 2 --kv_heads 2 --hidden 64 \
        --head_dim 32 --rope_dim 16 --mlp_dim 160 --target_vocab 1024 \
        --tok_fit_docs 32 --tok_fit_slice_toks 512 --max_steps 384 --compile 0 \
        --use_swa 0 --use_pointer 0 --use_upper_ttt 0 --log_every 64 >"$out/$arm.log" 2>&1 || { tail -24 "$out/$arm.log"; exit 1; }
    python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1]))["train_summary"]; assert d["steps"]==384 and d["total_tokens"]==393216 and [(s["T"],s["B"]) for s in d["stages"]]==[(1024,1)], d["stages"]' "$out/$arm/config.json"
    tail -1 "$out/$arm.log"
done
OMP_NUM_THREADS=1 python3 -I "$here/compare.py" "$data" "$panel" "$out"/{baseline,novelty,mean} | tee "$out/compare.log"
