"""Train-only local scoring preflight; never reads dev or estimates official BPB."""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task');import model as M
from nanotb.bpb import causal_check,stateless_probe_init,stateless_probe_check

torch.set_num_threads(1);ckpt=sys.argv[1];model=M.load(ckpt,'cpu').eval();data=np.memmap('/data/train/tokens.bin',dtype=np.uint32,mode='r')
# Pick a real boundary, not a hardcoded training offset.
for lo in range(0,len(data),65536):
    ends=np.flatnonzero(data[lo:lo+65536]==M.EOS_ID)+lo;ends=ends[(ends>=32)&(ends<len(data)-128)]
    if len(ends):break
else:raise AssertionError('no eligible training boundary')
e=int(ends[0]);a=data[e-31:e+33].astype(np.int64).tolist();b=torch.tensor(data[e+33:e+97].astype(np.int64))[None];x=torch.tensor(a)[None];assert x[0,31]==M.EOS_ID
probe=stateless_probe_init(model,a,'cpu',max_window=64,max_pos=13);first=model.logits(x);assert torch.isfinite(model.logits(b)).all();repeat=model.logits(x);stat=stateless_probe_check(model,probe,'cpu')
fresh=M.load(ckpt,'cpu').eval();reload=fresh.logits(x);assert first.shape==repeat.shape==reload.shape and first.shape[:2]==(1,64);assert all(torch.isfinite(t).all() for t in (first,repeat,reload));d=[(first-z).abs().max().item() for z in (repeat,reload)];assert max(d)<=0.001 and stat['ok']
c=causal_check(model,a,'cpu',seed=5363,max_window=64);print(json.dumps(dict(shape=list(first.shape),repeat_reload_max=d,stateless=stat,causal=c)),flush=True);assert c['ok'] and len(c['checks'])==8
