"""Shape-only metadata shortcut: paired operator times and complete train-only update parity."""
import json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as P
from paired_ce import ce_chunk
from check_deferred_ddp import digest
from floor_meta import with_floor_shortcut

torch.set_num_threads(1);seed=5341;native=P.M.build_doc_meta;fast=with_floor_shortcut(native)
floor=P.M.CONFIG['log_scaling_n_floor'];alpha=P.M.CONFIG['log_scaling_alpha']
def args(cuts):return torch.tensor(cuts,dtype=torch.int32),cuts[-1],floor,alpha
for n in (1,2,3,2048,floor,floor+1,2*floor):
    for cuts in ([0,n],[0,0,n//2,n//2,n]):
        a,b=native(*args(cuts)),fast(*args(cuts));assert len(a)==len(b)==6
        assert all(torch.equal(x,y) and x.dtype==y.dtype and x.is_contiguous()==y.is_contiguous() for x,y in zip(a,b))
        if n>floor and len(cuts)==2:assert a[2][-1]>1
for cuts in ([0,2048],list(range(0,2049,64)),[0,2*floor]):
    inputs=args(cuts);ts=[[],[]]
    for i in range(34):
        for k in ((0,1) if i%2 else (1,0)):
            fn=(native,fast)[k];t=time.perf_counter_ns()
            for _ in range(32):fn(*inputs)
            ts[k].append((time.perf_counter_ns()-t)/32000)
    a,b=[v[2:] for v in ts];print('N, docs, median us, median paired native/fast',cuts[-1],len(cuts)-1,[statistics.median(v) for v in (a,b)],statistics.median(x/y for x,y in zip(a,b)),flush=True)
T=64;data=np.memmap('/data/train/tokens.bin',np.uint32,'r');xs=[torch.from_numpy(data[i:i+T].astype(np.int64))[None] for i in np.random.default_rng(seed).integers(len(data)-T+1,size=6)]
c=dict(P.M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
def run(fn):
    P.M.build_doc_meta=fn;torch.manual_seed(seed);m=P.TrainNet(c);m.net.init_weights(seed);m.fn=ce_chunk;m.check=None;opt=P.MuonH(m.net);rows=[]
    for x in xs:
        cu,mx=P.M.doc_boundaries(x);m.zero_grad(set_to_none=True);l=m(x,cu,mx);l.backward();rows.append((l.item(),digest({n:p.grad for n,p in m.named_parameters()})));opt.step(.006,.002)
    return rows,digest(m.state_dict()),digest(opt.state_dict())
a,b=run(native),run(fast);assert a==b;print(json.dumps(dict(steps=len(a[0]),model=a[1],optimizer=a[2])))
