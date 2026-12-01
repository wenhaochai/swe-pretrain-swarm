"""Compare retained bytes, repeated VJPs and full-vocabulary real-token updates."""
import hashlib,sys,statistics,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as P
from deferred_dw import DeferredDW
from paired_ce import ExplicitCE,ce_chunk

seed=5330;torch.set_num_threads(1);torch.manual_seed(seed)
h=torch.randn(257,32,dtype=torch.bfloat16,requires_grad=True);W=torch.randn(128256,32,requires_grad=True);y=torch.randint(len(W),(len(h),))
def evaluate(cls):
    loss=cls.apply(h,W,y,ce_chunk,None);saved=[(str(t.dtype),t.untyped_storage().nbytes()) for t in loss.grad_fn.saved_tensors];grads=[]
    for scale in (1.,0.1273,-1.6543,0.,1.):
        grads.append(torch.autograd.grad(loss,(h,W),torch.tensor(scale),retain_graph=True))
    return loss.item(),saved,grads
ref=evaluate(ExplicitCE);alt=evaluate(DeferredDW);assert ref[0]==alt[0] and all(torch.equal(x,y) for a,b in zip(ref[2],alt[2]) for x,y in zip(a,b));assert ref[1][0]==alt[1][0] and ref[1][1][1]==2*alt[1][1][1];print('saved tensors',ref[1],alt[1],flush=True);del ref,alt,h,W

T=258;data=np.memmap('/data/train/tokens.bin',np.uint32,'r');xs=[torch.from_numpy(data[i:i+T].astype(np.int64))[None] for i in np.random.default_rng(seed).integers(len(data)-T+1,size=6)]
c=dict(P.M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
def replay(reverse):
    torch.manual_seed(seed);m=P.TrainNet(c);m.net.init_weights(seed);opt=P.MuonH(m.net);m.fn=ce_chunk;m.check=None;rows=[]
    for i,ids in enumerate(xs):
        k=int(i%4 in (1,2))^reverse;P.ExplicitCE=(ExplicitCE,DeferredDW)[k];cu,mx=P.M.doc_boundaries(ids);t=time.perf_counter();m.zero_grad(set_to_none=True);loss=m(ids,cu,mx);loss.backward();opt.step(.006,.002);rows.append((k,loss.item(),time.perf_counter()-t))
    d=hashlib.sha256()
    for v in m.state_dict().values():d.update(v.detach().contiguous().numpy().tobytes())
    return d.hexdigest(),rows
x,a=replay(0);y,b=replay(1);assert x==y and [v[1] for v in a]==[v[1] for v in b];ratios=[q[2]/p[2] if p[0] else p[2]/q[2] for p,q in zip(a[2:],b[2:])];print('model',x,'paired ratios',ratios,'median',statistics.median(ratios))
