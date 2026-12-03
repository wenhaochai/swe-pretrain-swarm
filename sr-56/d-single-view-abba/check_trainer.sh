#!/usr/bin/env bash
# CPU trainer integration only. Use an empty temporary output, never another run's checkpoint.
set -euo pipefail
root=$(dirname -- "$(realpath "$0")")
out=$(mktemp -d)
printf 'local smoke checkpoint: %s\n' "$out"
export CUDA_VISIBLE_DEVICES='' GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NANOTB_MODE=speedrun
python3 -IB -m torch.distributed.run --master_addr 127.0.0.1 --master_port "${PORT:-28756}" --nproc-per-node=8 \
  "$root/job/train.py" --data /data --out "$out" --seed 56 --compile 0 --max_steps 2 \
  --batch 8 --seq_len 128 --hidden 32 --heads 4 --kv_heads 2 --head_dim 8 --d_rel 8 --mlp_dim 64 \
  --layers 6 --attn_res_block 2 --loop_start 2 --loop_end 4 --rel_extent 16 --sliding_window 16 \
  --target_vocab 512 --tok_fit_docs 24 --tok_fit_slice_toks 128 --tok_fit_max_mb 4 --holdout_docs 0 \
  --meta_timeout_s 2 --stratify_shards 2 --smem_ce 0 --ce_chunk 64 --mtp_cap 16 --log_every 1
python3 -IB - "$out" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1]); rows = json.loads((out/'replay.json').read_text())
assert [r['view'] for r in rows] == ['stock', 'squeeze', 'squeeze', 'stock']
for r in rows:
    assert r['tiles'] == 16 and r['checkpoint'] and r['split_checkpoint']
    assert len(r['losses']) == 11 and r['losses'] == rows[0]['losses']
    assert r['arg_bytes'] == rows[0]['arg_bytes'] > 0 and r['train_arg_bpb'] == rows[0]['train_arg_bpb']
clock = list(map(json.loads, (out/'clock.jsonl').read_text().splitlines()))
assert clock[0]['world_size'] == 8 and [r['step'] for r in clock[1:]] == [1,2]
PY
python3 -IB "$root/check_reload.py" "$root/job" "$out"
