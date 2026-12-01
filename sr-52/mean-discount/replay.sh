#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
code=$1; fit=$2; seed=$3; short=$4; long=$5; dest=$6
mkdir "$dest"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 NANOTB_MODE=speedrun
for t in 256 1024; do
    if [[ $t == 256 ]]; then ref=$short; else ref=$long; fi
    out=$dest/t$t; mkdir "$out"
    python3 -I "$code/train.py" --data "$fit" --out "$out" --seed "$seed" --seq_len "$t" --batch "$((1024/t))" --prog_3stage 0 --layers 2 --heads 2 --kv_heads 2 --hidden 64 --head_dim 32 --rope_dim 16 --mlp_dim 160 --target_vocab 1024 --tok_fit_docs 32 --tok_fit_slice_toks 512 --max_steps 384 --compile 0 --use_swa 0 --use_pointer 0 --use_upper_ttt 0 --log_every 64 >"$out/train.log" 2>&1 || { tail -20 "$out/train.log"; exit 1; }
    python3 -I "$here/audit_steps.py" verify "$out" "$ref"
done
