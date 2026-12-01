"""Distinguish intra-pilot equality from equality to the parent's autograd CE."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task')
import model as M
from paired_ce import ExplicitCE,reference,ce_chunk
from optim import MuonH


def parent(h,W,y):
    def ce(x,target):return F.cross_entropy(F.linear(x,W.bfloat16()).float(),target,reduction='sum')
    return sum(checkpoint(ce,h[i:i+256],y[i:i+256],use_reentrant=False) for i in range(0,len(y),256))/len(y)


def loss(arm,h,W,y):
    return parent(h,W,y) if arm=='parent' else ExplicitCE.apply(h,W,y,reference if arm=='onehot' else ce_chunk,None)


def diff(a,b):return dict(changed=int((a!=b).sum()),max_abs=float((a.float()-b.float()).abs().max()))


torch.set_num_threads(1);torch.manual_seed(5308)
for n in (31,256,257):
    h=torch.randn(n,32).bfloat16().requires_grad_();W=(torch.randn(2048,32)*0.1).requires_grad_();y=torch.randint(len(W),(n,));out=[]
    for arm in ('parent','onehot','indexed'):
        l=loss(arm,h,W,y);out.append((l.detach(),*torch.autograd.grad(l,(h,W))))
    assert all(torch.equal(a,b) for a,b in zip(*out[1:]))
    print(json.dumps(dict(n=n,parent_vs_explicit={k:diff(a,b) for k,a,b in zip(('loss','dh','dw'),out[0],out[1])})),flush=True)

T=258;c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
tokens=np.memmap('/data/train/tokens.bin',np.uint32,'r');rng=np.random.default_rng(5308);seqs=[torch.tensor(tokens[o:o+T].astype(np.int64))[None] for o in rng.integers(len(tokens)-T+1,size=6)]

def trajectory(arm):
    model=M.Inkling2Mini(c);model.init_weights(5308);opt=MuonH(model);rows=[]
    for ids in seqs:
        cu,mx=M.doc_boundaries(ids);model.zero_grad(set_to_none=True);h=model.hidden(ids.flatten(),cu,mx);l=loss(arm,h[:-1],model.lm_head.weight,ids[0,1:]);l.backward();opt.step(.006,.002);rows.append(l.item())
    return rows,model.state_dict()

p,a=trajectory('parent');q,b=trajectory('indexed');ds=[diff(a[k],b[k]) for k in a];print(json.dumps(dict(parent=p,indexed=q,changed_tensors=sum(d['changed']>0 for d in ds),tensors=len(ds),largest_final_delta=max(d['max_abs'] for d in ds))))
