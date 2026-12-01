#!/bin/bash
# Pass a TRAIN fixture root, its repository-disjoint TRAIN panel directory and a new scratch directory.
set -euo pipefail
code=$(cd "$(dirname "$0")/recipe" && pwd); fit=$1; panel=$2; dest=$3
mkdir "$dest"
export CUDA_VISIBLE_DEVICES='' GLOO_SOCKET_IFNAME=lo OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 NANOTB_MODE=speedrun
python -IB -m torch.distributed.run --rdzv_backend static --master_addr 127.0.0.1 --master_port "${MASTER_PORT:-29549}" --nproc_per_node 2 --no-python python -IB "$code/train.py" --smoke --steps 64 --data "$fit" --out "$dest/ckpt"
python -IB - "$code" "$panel" "$dest" <<'PY'
import sys, gzip, json, math
from pathlib import Path
import numpy as np
import torch
code,panel,root=map(Path,sys.argv[1:]); sys.path.append('/task'); from nanotb import score
ck=root/'ckpt'; stats=json.loads((ck/'train_stats.json').read_text()); assert (stats['world'],stats['steps'],stats['input_tokens'])==(2,64,32768) and len(stats['swa_steps'])==5
w=torch.load(ck/'model.pt',weights_only=True,map_location='cpu'); g=[float(v.norm()) for k,v in w.items() if k.endswith('head_gate')]; assert len(g)==2 and all(math.isfinite(x) and x>0 for x in g)
ids=set(np.load(panel/'eval_ids.npy',allow_pickle=False)[:3]); assert len(ids)==3
held=root/'held.jsonl'
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f,held.open('x') as o:
    for i,line in enumerate(f):
        if i in ids: o.write(line)
        if i==max(ids): break
r=score.worker(str(code),str(ck),str(held),0,1,None,device=torch.device('cpu'),causal=True,stateless=True)
assert r['sessions']==3 and r['bytes_args']>0 and math.isfinite(r['bits_args']); assert not r['roundtrip_failures'] and not r['offset_failures']
assert r['causal']['ok'] and r['stateless']['ok'] and not r['stateless'].get('skipped')
report=dict(stats=stats,gate_norms=g,sessions=r['sessions'],argument_bytes=r['bytes_args'],causal=r['causal'],stateless=r['stateless'],roundtrip=True,offsets=True)
(root/'verify.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report),flush=True)
PY
