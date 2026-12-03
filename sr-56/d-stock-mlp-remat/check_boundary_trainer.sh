#!/usr/bin/env bash
# Run against a trusted checkout of sr-56/d-mlp-remat-abba@0f3cf4b13 (experiment directory).
set -euo pipefail
parent=$(realpath "$1"); here=$(dirname -- "$(realpath "$0")")
scratch=$(mktemp -d /tmp/sr56-boundary.XXXXXXXX); trap 'rm -rf -- "$scratch"' EXIT
cd "$scratch"; mkdir out tmp
export CUDA_VISIBLE_DEVICES='' GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NANOTB_MODE=speedrun
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/cache" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
unset TORCH_COMPILE_DISABLE TORCHDYNAMO_DISABLE
ranks=${RANKS:-2}
python3 -IB -m torch.distributed.run --nnodes=1 --nproc-per-node="$ranks" --master-addr=127.0.0.1 --master-port="${PORT:-29653}" \
  "$here/boundary_trainer.py" "$parent/job" --data /data --out "$scratch/out" --seed 56 --paired_replay 1 --compile 1 --max_steps 2 \
  --batch "$ranks" --seq_len 128 --hidden 32 --heads 4 --kv_heads 2 --head_dim 8 --d_rel 8 --mlp_dim 64 \
  --layers 12 --attn_res_block 3 --loop_start 3 --loop_end 9 --rel_extent 16 --sliding_window 16 \
  --target_vocab 512 --tok_fit_docs 24 --tok_fit_slice_toks 128 --tok_fit_max_mb 4 --holdout_docs 0 \
  --meta_timeout_s 2 --stratify_shards 2 --smem_ce 0 --ce_chunk 64 --mtp_cap 16 --log_every 1 2>&1 | tee log
python3 -IB - "$ranks" <<'PY'
import json,math,re,sys
from pathlib import Path
ranks=int(sys.argv[1]); log=Path('log').read_text(); rows=json.loads(Path('out/replay.json').read_text()); assert [r['budget'] for r in rows]==[1.,.75,.75,1.]
assert len(rows[0]['losses'])==11 and all(math.isfinite(v) for v in rows[0]['losses']) and rows[0]['arg_bytes']>0
for r in rows:
    assert r['world_size']==r['state_match_ranks']==ranks and r['state_match_all_ranks'] and r['checkpoint'] and r['split_checkpoint'] and r['tiles']==16
    assert all(r[k]==rows[0][k] for k in ('losses','train_arg_bpb','arg_bytes'))
checks=list(map(json.loads,re.findall(r'\[boundary-ok\] (\{[^}]*\})',log)))
assert sorted(q['rank'] for q in checks)==list(range(ranks)) and all(q['post_skips']==(0 if q['policy']=='dense' else 96) for q in checks)
summary=json.loads(Path('out/config.json').read_text())['train_summary']; assert summary['steps']==2 and summary['replay']['parity_ok']
print('PASS matched 11-update trajectories, sharded state, phase selections and two fresh updates')
PY
python3 -IB "$parent/check_reload.py" "$parent/job" "$scratch/out"
