#!/usr/bin/env bash
# bash reproduce_crop_pair.sh ADJACENT_CODE INTERLEAVED_CODE DATA_ROOT OUTPUT_PARENT SEED FIT_SESSIONS
# ADJACENT_CODE: sr-69/exp01-hybrid-1h@221e792d; INTERLEAVED_CODE: this experiment.
set -euo pipefail
[[ $# == 6 ]] || { echo 'expected ADJACENT_CODE INTERLEAVED_CODE DATA_ROOT OUTPUT_PARENT SEED FIT_SESSIONS' >&2; exit 2; }
adj=$(realpath "$1"); alt=$(realpath "$2"); data=$(realpath "$3"); parent=$(realpath "$4"); seed=$5; nfit=$6
[[ "$nfit" == 16 || "$nfit" == 64 ]] || { echo 'FIT_SESSIONS must be 16 or 64' >&2; exit 2; }
score=$(dirname "$(realpath "$0")")/call_position_check.py
out=$(mktemp -d "$parent/crop-pair.XXXXXX"); echo "$out"
python -I - "$data" "$out/slice" "$nfit" <<'PY'
import gzip, itertools, sys
from pathlib import Path
import numpy as np
root, dest = map(Path, sys.argv[1:3]); n = int(sys.argv[3]); s = root/'train'; d = dest/'train'; d.mkdir(parents=True)
np.save(d/'offsets.npy', np.load(s/'offsets.npy', mmap_mode='r')[:n]); (d/'tokens.bin').symlink_to(s/'tokens.bin'); (dest/'tokenizer.json').symlink_to(root/'tokenizer/tokenizer.json')
with gzip.open(s/'sessions.jsonl.gz','rb') as a, gzip.open(d/'sessions.jsonl.gz','wb') as b: b.writelines(itertools.islice(a,n))
PY
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2 RAYON_NUM_THREADS=1
for arm in adjacent interleaved; do
    code=$adj; if [[ "$arm" == interleaved ]]; then code=$alt; fi
    python -IB "$code/train.py" --data "$out/slice" --out "$out/$arm" --seed "$seed" --batch 2 --seq_len 512 --hidden 64 --layers 2 --mlp_dim 128 --heads 2 --kv_heads 2 --head_dim 32 --target_vocab 1024 --tok_fit_docs 12 --tok_fit_slice_toks 256 --tok_fit_max_mb 4 --max_steps 128 --compile 0 --ce_chunk 256 --log_every 32 >"$out/$arm.log" 2>&1 || { tail -20 "$out/$arm.log" >&2; exit 1; }
    tail -1 "$out/$arm.log"
done
cmp "$out/adjacent/custom_tok.json" "$out/interleaved/custom_tok.json"
FIT_PREFIX_SESSIONS=$nfit OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -IB "$score" "$alt" "$out/adjacent" "$out/interleaved" "$data/train/sessions.jsonl.gz" 336 400 all | tee "$out/score.txt"
