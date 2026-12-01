#!/bin/bash
set -eu
here=$(cd "$(dirname "$0")" && pwd)
code=$1; parent=$2; seed=$3; fit=$4; data=$5; panel=$6; out=$7
mkdir "$out"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 NANOTB_MODE=speedrun
python3 -I "$code/train.py" --data "$fit" --out "$out" --seed "$seed" --seq_len 256 --batch 4 --layers 2 --heads 2 --kv_heads 2 --hidden 64 --head_dim 32 --rope_dim 16 --mlp_dim 160 --target_vocab 1024 --tok_fit_docs 32 --tok_fit_slice_toks 512 --max_steps 384 --compile 0 --use_swa 0 --use_pointer 0 --use_upper_ttt 0 --log_every 64 >"$out/train.log" 2>&1 || { tail -20 "$out/train.log"; exit 1; }
tail -1 "$out/train.log"
OMP_NUM_THREADS=1 python3 -I "$here/score.py" "$code" "$parent" "$out" "$data" "$panel"
