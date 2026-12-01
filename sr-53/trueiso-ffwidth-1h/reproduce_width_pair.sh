#!/usr/bin/env bash
# CPU diagnostic only. Run with bash; nothing here belongs in the GPU submission.
# DATA_ROOT contains train/{tokens.bin,offsets.npy,sessions.jsonl.gz} and tokenizer/tokenizer.json.
set -euo pipefail
if [[ $# != 6 ]]; then
  echo 'Usage: bash reproduce_width_pair.sh TRAIN_CODE DATA_ROOT CALL_POSITION_CHECK OUTPUT_PARENT SEED STEPS' >&2
  exit 2
fi
code=$(realpath "$1"); data=$(realpath "$2"); scorer=$(realpath "$3"); seed=$5; steps=$6
work=$(mktemp -d "$(realpath "$4")/width-pair.XXXXXX"); echo "Working directory: $work"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
python -I - "$data" "$work/input" <<'PY'
from pathlib import Path
import gzip, itertools, sys
import numpy as np
src, dst = map(Path, sys.argv[1:]); tr = dst/'train'; tr.mkdir(parents=True)
(dst/'tokenizer.json').symlink_to(src/'tokenizer/tokenizer.json')
(tr/'tokens.bin').symlink_to(src/'train/tokens.bin')
np.save(tr/'offsets.npy', np.load(src/'train/offsets.npy', allow_pickle=False)[:96])
with gzip.open(src/'train/sessions.jsonl.gz','rb') as f, gzip.open(tr/'sessions.jsonl.gz','wb') as out:
    out.writelines(itertools.islice(f, 96))
PY
for ff in 128 192; do
  python "$code/train.py" --data "$work/input" --out "$work/ff$ff" --seed "$seed" \
    --layers 2 --hidden 64 --mlp_dim "$ff" --heads 2 --kv_heads 2 --head_dim 32 --rope_dim 32 \
    --seq_len 512 --batch 2 --max_steps "$steps" --compile 0 --target_vocab 1024 --tok_fit_docs 64 \
    --tok_fit_max_mb 4 --dyn_holdout_docs 4 --dyn_eval 0 --pointer_fit_docs 8 --log_every 32 \
    >"$work/ff$ff.log" 2>&1
done
cmp "$work/ff128/custom_tok.json" "$work/ff192/custom_tok.json"
# The scorer's historical adjacent/alternate labels mean narrow/wide respectively here.
python -IB "$scorer" "$code" "$work/ff128" "$work/ff192" "$data/train/sessions.jsonl.gz" 400 432 all
