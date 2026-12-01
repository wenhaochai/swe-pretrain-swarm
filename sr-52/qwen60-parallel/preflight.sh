#!/bin/bash
# Two-rank CPU test of the packed code. Pass a TRAIN fixture, held TRAIN session, new output directory.
set -eu -o pipefail
code=$(cd "$(dirname "$0")/recipe" && pwd); fit=$1; held=$2; dest=$3; mkdir "$dest"
export GLOO_SOCKET_IFNAME=lo CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 NANOTB_MODE=speedrun
python3 -IB -m torch.distributed.run --rdzv_backend static --master_addr 127.0.0.1 --master_port "${MASTER_PORT:-29552}" --nproc_per_node 2 --no-python python3 -IB "$code/train.py" --smoke --data "$fit" --out "$dest/ckpt" --steps 64
python3 -IB - "$code" "$held" "$dest" <<'PY'
import sys,json
from pathlib import Path
import torch
sys.path.append('/task');from nanotb import score
code,held,out=map(Path,sys.argv[1:]); ck=out/'ckpt'; st=json.loads((ck/'train_stats.json').read_text());assert (st['steps'],st['world'],st['input_tokens'])==(64,2,32768) and len(st['swa_steps'])==5
cpu=torch.device('cpu'); m=score.load_model(str(code),str(ck),cpu); row=json.loads(held.read_text().splitlines()[0]); ids=m.tokenize(row['text']); x=torch.tensor(ids[:128])[None]; y=m.logits(x); m.logits(torch.tensor(ids[-98:])[None]);assert torch.equal(y,m.logits(x))
r=score.worker(str(code),str(ck),str(held),0,1,str(out/'score.json'),device=cpu); assert r['causal']['ok'] and not r['roundtrip_failures'] and not r['offset_failures'] and r['bytes_args']>0; print('TRAIN-only score probe',r['bytes_args'],r['bits_args']/r['bytes_args'],r['causal']['max_diff'])
PY
