"""One fresh CPU process per timed arm. Train-mode coverage is separate from timing."""
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
here=Path(__file__).resolve().parent; src=here.parent/'inkling-dkv-pilot'
assert hashlib.sha256((src/'model.py').read_bytes()).hexdigest()=='bafa2c1282589d84b16c6d7292eeaa66ecd2b51e920ec8070c5668f909b73cb8'
sys.path[:0]=[str(here),str(src)]
import model as M
from optim import MuonH
from empty_start import build,empty_model,init_weights
from paired_ce import ExplicitCE,reference

mode=sys.argv[1];seed=int(sys.argv[2]);torch.set_num_threads(1);torch.manual_seed(seed);c=dict(M.CONFIG)
def digest(net):
    h=hashlib.sha256()
    for k,t in net.state_dict().items(): h.update(k.encode());h.update(memoryview(t.contiguous().numpy()).cast('B'))
    return h.hexdigest()

if mode in ('baseline','empty'):
    state=torch.get_rng_state();start=perf_counter()
    if mode=='baseline': net=M.Inkling2Mini(c).to('cpu');init_weights(net,seed)
    else: net=build(M,c,'cpu',seed)
    print(json.dumps(dict(mode=mode,seed=seed,seconds=perf_counter()-start,sha=digest(net),global_rng_changed=not torch.equal(state,torch.get_rng_state()))));sys.exit()

assert mode=='train';c.update(hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
base=M.Inkling2Mini(c);base.init_weights(seed);cand=empty_model(M,c,'cpu')
with torch.no_grad():
    for p in cand.parameters():p.fill_(float('nan'))
init_weights(cand,seed);assert all(torch.isfinite(p).all() for p in cand.parameters()) and digest(base)==digest(cand)
opts=list(map(MuonH,(base,cand)));data=np.memmap('/data/train/tokens.bin',np.uint32,'r');rng=np.random.default_rng(seed);losses=[]
for _ in range(4):
    j=int(rng.integers(len(data)-32));ids=torch.tensor(data[j:j+32].astype(np.int64));cu,mx=M.doc_boundaries(ids[None]);pair=[]
    for net,opt in zip((base,cand),opts):
        net.zero_grad(set_to_none=True);h=net.hidden(ids,cu,mx);l=ExplicitCE.apply(h[:-1],net.lm_head.weight,ids[1:],reference,None);l.backward();opt.step(.006,.002);pair.append(l.item())
    assert pair[0]==pair[1] and digest(base)==digest(cand);losses.append(pair[0])
print(json.dumps(dict(seed=seed,losses=losses,parameters=len(list(cand.parameters())),final_sha=digest(cand))))
