#!/bin/bash
set -eu -o pipefail
here=$(cd "$(dirname "$0")" && pwd)
code=$1; fit=$2; data=$3; panel=$4; parent=$5; seed=$6; dest=$7
mkdir "$dest"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 NANOTB_MODE=speedrun
for mode in cluster spread; do
    out=$dest/$mode; mkdir "$out"
    GROUP_ROWS=$mode python3 -I "$code/train.py" --data "$fit" --out "$out" --seed "$seed" --seq_len 256 --batch 4 --prog_3stage 0 --layers 2 --heads 2 --kv_heads 2 --hidden 64 --head_dim 32 --rope_dim 16 --mlp_dim 160 --target_vocab 1024 --tok_fit_docs 32 --tok_fit_slice_toks 512 --max_steps 384 --compile 0 --use_swa 0 --use_pointer 0 --use_upper_ttt 0 --log_every 64 >"$out/train.log" 2>&1 || { tail -20 "$out/train.log"; exit 1; }
    grep '^\[block\]' "$out/train.log" > "$out/blocks"; test "$(wc -l < "$out/blocks")" -eq 96
    awk '/^\[exposure\]/{n++;args+=$3;empty+=($3==0);w+=$4/$5} END{print "steps, args, empty steps, mean arg weight share",n,args,empty,w/n;exit(n!=384)}' "$out/train.log"
done
cmp "$dest/cluster/blocks" "$dest/spread/blocks"
OMP_NUM_THREADS=1 python3 -I "$here/compare.py" "$data" "$panel" "$parent" "$dest"/{cluster,spread} | tee "$dest/compare.log"
