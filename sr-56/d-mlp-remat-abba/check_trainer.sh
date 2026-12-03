#!/usr/bin/env bash
# CPU/Gloo ranks, full matched replay followed by a new two-update fit.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
scratch=$(mktemp -d /tmp/remat56.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
ranks=${RANKS:-2}
out=$scratch/out
mkdir "$out" "$scratch/tmp"
cd "$scratch"
export CUDA_VISIBLE_DEVICES='' GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NANOTB_MODE=speedrun
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$scratch/tmp" XDG_CACHE_HOME="$scratch/cache" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
unset TORCH_COMPILE_DISABLE TORCHDYNAMO_DISABLE
python3 -IB -m torch.distributed.run --nnodes=1 --nproc-per-node="$ranks" --master-addr=127.0.0.1 --master-port="${PORT:-28756}" \
  "$root/job/train.py" --data /data --out "$out" --seed 56 --paired_replay 1 --compile 1 --max_steps 2 \
  --batch "$ranks" --seq_len 128 --hidden 32 --heads 4 --kv_heads 2 --head_dim 8 --d_rel 8 --mlp_dim 64 \
  --layers 6 --attn_res_block 2 --loop_start 2 --loop_end 4 --rel_extent 16 --sliding_window 16 \
  --target_vocab 512 --tok_fit_docs 24 --tok_fit_slice_toks 128 --tok_fit_max_mb 4 --holdout_docs 0 \
  --meta_timeout_s 2 --stratify_shards 2 --smem_ce 0 --ce_chunk 64 --mtp_cap 16 --log_every 1 \
  2>&1 | tee "$scratch/trainer.log"
python3 -IB - "$out" "$scratch/trainer.log" "$ranks" <<'PY'
import json, math, re, sys
from pathlib import Path
out, log = map(Path, sys.argv[1:3])
ranks = int(sys.argv[3])
lines = log.read_text().splitlines()
def logged(tag):
    return [json.loads(s[len(tag):]) for s in lines if s.startswith(tag)]

ops = logged('[remat-op] ')
assert len(ops) == 1 and ops[0]['device'] == 'cpu' and ops[0]['all_ranks_exact_output_vjps'] == [1]*7
assert ops[0]['all_ranks_reused_warm_arms'] and ops[0]['all_ranks_saved_reduction']
rows = json.loads((out/'replay.json').read_text())
printed = logged('[remat_replay] ')
order = [1.0, 0.75, 0.75, 1.0]
assert len(rows) == len(printed) == 4, 'expected four saved and four logged replay blocks'
digests = [r.pop('rank0_state_digest') for r in printed]
assert len(set(digests)) == 1 and re.fullmatch('[0-9a-f]{64}', digests[0]), digests
for source in (rows, printed):
    for i, r in enumerate(source):
        assert type(r['budget']) in (float, int) and r['budget'] == order[i], (i, r['budget'])
        assert r['block'] == i and r['tiles'] == 16 and r['peak_gib'] == 0
        assert r['state_match_all_ranks'] is True and r['state_match_ranks'] == r['world_size'] == ranks
        assert r['checkpoint'] is True and r['split_checkpoint'] is True
        assert len(r['ms']) == len(r['losses']) == 11 and all(math.isfinite(t) and t > 0 for t in r['ms'])
        assert all(math.isfinite(v) for v in r['losses']) and r['losses'] == rows[0]['losses']
        assert r['arg_bytes'] == rows[0]['arg_bytes'] > 0
        assert math.isfinite(r['train_arg_bpb']) and r['train_arg_bpb'] == rows[0]['train_arg_bpb']
assert printed == rows, 'stdout replay differs from replay.json'

clock = list(map(json.loads, (out/'clock.jsonl').read_text().splitlines()))
assert clock[0]['event'] == 'init' and clock[0]['world_size'] == ranks and [r['step'] for r in clock[1:]] == [1, 2]
fit = json.loads((out/'config.json').read_text())['train_summary']
summary = fit['replay']
assert summary['parity_ok'] is True and summary['state_match_all_ranks'] is True
assert summary['order'] == order and summary['tiles'] == 16
summaries = logged('[replay_summary] ')
assert summaries and all(s == summary for s in summaries), 'missing or inconsistent replay summary'
assert fit['steps'] == 2 and [p['step'] for p in fit['step_curve']] == [1, 2]
assert all(math.isfinite(p['loss']) for p in fit['step_curve'])
assert [int(m[1]) for s in lines if (m := re.match(r'^step=\s*(\d+)\s', s))] == [1, 2]
assert any(s.startswith('[done] Inkling2Mini steps=2 ') for s in lines), 'fresh fit did not finish'
for name in ('custom_tok.json', 'model.pt'):
    assert (out/name).stat().st_size > 0, name
PY
python3 -IB "$root/check_reload.py" "$root/job" "$out"
printf '%s\n' 'PASS CPU trainer: four AOT replay blocks, all Gloo ranks, two fresh fit steps and private reload'
