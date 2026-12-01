"""Compare the real checkpoint boundary, not a simulated RNG snapshot."""
import argparse
import copy
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
sys.path[:0]=[str(Path(__file__).resolve().parent),str(a.source.resolve())]
from deterministic_checkpoint import deterministic_checkpoint
import train
M=train.M; ck=(M.grad_ckpt,deterministic_checkpoint)
torch.set_num_threads(1); torch.manual_seed(a.seed);rng=np.random.default_rng(a.seed)

def timed_block(idx):
    c=dict(M.CONFIG,vocab=256,layers=9,loop_start=3,loop_end=6)
    net=M.Inkling2Mini(c);net.init_weights(a.seed);block=net.layers[idx];del net
    n=64;d=c['hidden'];cu=torch.tensor([0,31,n],dtype=torch.int32)
    meta=(*M.build_doc_meta(cu,n,c['log_scaling_n_floor'],c['log_scaling_alpha']),cu)
    x=torch.randn(n,d,dtype=torch.bfloat16,requires_grad=True)
    prior=[torch.randn_like(x,requires_grad=True)]
    msgs=tuple(torch.randn_like(x,requires_grad=True) for _ in range(4));allp=[x,*prior,*msgs,*block.parameters()]
    checked=None;rows=[]
    for i in range(9):
        row=[None,None]
        for arm in ((0,1) if (i+a.seed)%2==0 else (1,0)):
            for v in allp:v.grad=None
            state=torch.get_rng_state();t=perf_counter();y,_=ck[arm](block,x,prior,msgs,meta,use_reentrant=False)
            if not i: assert torch.equal(state,torch.get_rng_state())
            y.float().square().mean().backward();row[arm]=perf_counter()-t
            assert torch.equal(state,torch.get_rng_state())
            if not i:
                snap=[y.detach().clone(),*[None if v.grad is None else v.grad.clone() for v in allp]]
                if checked is not None:assert all((l is r) if l is None or r is None else torch.equal(l,r) for l,r in zip(checked,snap))
                checked=snap
        if i:rows.append(row)
    return dict(layer=idx,seconds=rows,ratio=median(x/y for x,y in rows))

def replay():
    c=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=8,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=4,loop_end=6,n_layers_per_attn_res_block=2,checkpoint_loop=True)
    base=M.Inkling2Mini(c);base.init_weights(a.seed);nets=[base,copy.deepcopy(base)];opts=[train.MuonH(m) for m in nets]
    tokens=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy');cu=torch.tensor([0,32,64],dtype=torch.int32);rows=[]; losses=[]
    for i in range(8):
        docs=[]
        while len(docs)<2:
            lo,hi=off[rng.integers(len(off))];
            if hi-lo<33:continue
            s=rng.integers(lo,hi-32);docs.append(np.array(tokens[s:s+33]%256,dtype=np.int64))
        b=torch.from_numpy(np.stack(docs));row=[None,None];pair=[None,None]
        for k in ((0,1) if (a.seed+i)%2==0 else (1,0)):
            M.grad_ckpt=ck[k];net=nets[k];state=torch.get_rng_state();t=perf_counter();net.zero_grad(set_to_none=True)
            h=net.hidden(b[:,:-1].reshape(-1),cu,32);loss=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),b[:,1:].reshape(-1));loss.backward();opts[k].step(.01,.004);row[k]=perf_counter()-t
            pair[k]=loss.item();assert torch.equal(state,torch.get_rng_state())
        assert pair[0]==pair[1];rows.append(row);losses.append(pair[0])
    M.grad_ckpt=ck[0];assert all(torch.equal(x,y) for x,y in zip(*[m.parameters() for m in nets]))
    return dict(seconds=rows,losses=losses,ratio=median(x/y for x,y in rows),after_first_ratio=median(x/y for x,y in rows[1:]))
print(json.dumps(dict(seed=a.seed,blocks=[timed_block(i) for i in (4,5)],replay=replay())))
