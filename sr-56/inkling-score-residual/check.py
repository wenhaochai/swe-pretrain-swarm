import hashlib, importlib.util, json, sys, time
from pathlib import Path
from statistics import median
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F

owner,patched=map(Path,sys.argv[1:3]);seed=int(sys.argv[3]);trained=sys.argv[4]=='trained';torch.set_num_threads(1);torch.manual_seed(seed)
for path,digest in [(owner/'model.py','e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'),(owner/'train.py','cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'),(patched,'a97278518a5917e15379ec16ad20ff97bccb873e5118deffbdd0a63454e8d378')]:assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
sys.path.insert(0,str(owner.resolve()));import train
spec=importlib.util.spec_from_file_location('score_model',patched);alt=importlib.util.module_from_spec(spec);spec.loader.exec_module(alt)
M=train.M;cfg=dict(M.CONFIG,vocab=1024)
if trained:cfg.update(hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2)
net=M.Inkling2Mini(cfg);net.init_weights(seed)
rng=np.random.default_rng(seed);src=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy',allow_pickle=False)
def draw(n):
    while True:
        lo,hi=off[rng.integers(len(off))]
        if hi-lo>=n:break
    pos=rng.integers(lo,hi-n+1);return torch.tensor((src[pos:pos+n]%1024).astype(np.int64)).view(1,-1)
if trained:
    opt=train.MuonH(net);cu=torch.tensor([0,64],dtype=torch.int32)
    for _ in range(8):
        y=draw(65);net.zero_grad(set_to_none=True);h=net.hidden(y[0,:-1],cu,64);loss=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),y[0,1:]);loss.backward();opt.step(.01,.004)
    del opt;net.zero_grad(set_to_none=True)
cand=alt.Inkling2Mini(cfg);cand.load_state_dict(net.state_dict());sc=[m._M(n.eval(),None,torch.device('cpu'),cfg['seq_len']) for m,n in [(M,net),(alt,cand)]]
# At the old regression site, even a set scoring flag must not change training gradients.
xs=[torch.randn(24,64,dtype=torch.bfloat16) for _ in range(3)]+[torch.randn(24,64),torch.randn(64)];up=torch.randn(24,64)
for flag in (False,True):
    marker=alt._SCORE_RESIDUAL_CASTS.set(flag);grads=[]
    try:
        for m in (M,alt):
            p=[t.clone().requires_grad_() for t in xs];out=m._BLOCK_AR(p[:3],p[3],p[4],1e-6);out.backward(up);grads.append([t.grad for t in p])
        assert all(torch.equal(x,y) for x,y in zip(*grads))
    finally:alt._SCORE_RESIDUAL_CASTS.reset(marker)
x=draw(128);other=draw(128);mut=torch.cat((x[:,:64],other[:,64:]),1)
calls=[];orig=alt._BLOCK_AR
def trace(blocks,*args):
    calls.append((alt._SCORE_RESIDUAL_CASTS.get(),torch.is_grad_enabled(),len(blocks)));return orig(blocks,*args)
with patch.object(alt,'_BLOCK_AR',trace):z=sc[1].logits(x)
assert any(n>0 for _,_,n in calls) and all(f and not g for f,g,_ in calls) and not alt._SCORE_RESIDUAL_CASTS.get()
with patch.object(cand,'hidden',side_effect=RuntimeError('sentinel')):
    try:sc[1].logits(x);raise AssertionError('missing exception')
    except RuntimeError as e:assert str(e)=='sentinel'
assert not alt._SCORE_RESIDUAL_CASTS.get();assert torch.equal(sc[0].logits(x),z) and torch.equal(z[:,:64],sc[1].logits(mut)[:,:64]);sc[1].logits(other);assert torch.equal(z,sc[1].logits(x))
pairs=[]
for i in range(8):
    x=draw(128);walls=[None,None];zs=[]
    for k in ((seed+i)%2,(seed+i+1)%2):
        t=time.perf_counter();zs.append(sc[k].logits(x));walls[k]=time.perf_counter()-t
    assert torch.equal(*zs);pairs.append(walls)
print(json.dumps(dict(seed=seed,trained=trained,calls=len(calls),with_completed_states=sum(n>0 for _,_,n in calls),pairs=pairs,paired_ratio=median(a/b for a,b in pairs)),indent=2))
