import hashlib, importlib.util, json, sys, time
from pathlib import Path
from statistics import median
import numpy as np
import torch

owner,patched=map(Path,sys.argv[1:3]);seed=int(sys.argv[3]);torch.set_num_threads(1);torch.manual_seed(seed)
for path,digest in [(owner/'model.py','e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'),(owner/'train.py','cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'),(patched,'776512c9e035dafea96793a4a826c68eee1b183a2b65e300b529af9a3d57a038')]:assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
sys.path.insert(0,str(owner.resolve()));import train
spec=importlib.util.spec_from_file_location('candidate',patched);other=importlib.util.module_from_spec(spec);spec.loader.exec_module(other)
mods=[train.M,other];assert mods[0]._BLOCK_AR is not mods[1]._BLOCK_AR

def delta(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape
    return dict(count=int((a!=b).sum()),maximum=float((a.float()-b.float()).abs().max()))

def eql(a,b):
    if torch.is_tensor(a):return a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(eql(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(eql(x,y) for x,y in zip(a,b))
    return a==b

fixtures=[]
for dtype in (torch.float32,torch.bfloat16):
    for multi in (False,True):
        blocks=[torch.randn(96,64).to(dtype) for _ in range(3)];partial=torch.randn(96,64);query=torch.randn((3,1,64) if multi else (64,));up=torch.randn(3,96,64) if multi else torch.randn(96,64)
        def arm(k):
            xs=[t.detach().clone().requires_grad_() for t in [*blocks,partial,query]];out=mods[k]._BLOCK_AR(xs[:-2],xs[-2],xs[-1],1e-6)
            if multi:out=torch.stack(out)
            out.backward(up);return out.detach(),[t.grad for t in xs]
        (a,ga),(b,gb)=arm(0),arm(1);assert torch.equal(a,b)
        ds=[delta(x,y) for x,y in zip(ga,gb)];fixtures.append(dict(dtype=str(dtype),multi=multi,forward_equal=True,grads=ds));assert dtype!=torch.float32 or not any(d['count'] for d in ds)

cfg=dict(train.M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
nets=[m.Inkling2Mini(cfg) for m in mods];nets[0].init_weights(seed);nets[1].load_state_dict(nets[0].state_dict());opts=[train.MuonH(n) for n in nets];buf=[torch.empty_like(n.lm_head.weight) for n in nets]
rng=np.random.default_rng(seed);src=np.memmap('/data/train/tokens.bin',np.uint32,'r');offs=np.load('/data/train/offsets.npy',allow_pickle=False);cu=torch.tensor([0,32,64],dtype=torch.int32);mask=torch.ones(64);mask[31::32]=0;rows=[]
for i in range(8):
    parts=[]
    while len(parts)<2:
        lo,hi=offs[rng.integers(len(offs))];
        if hi-lo<32:continue
        s=rng.integers(lo,hi-31);parts.append(src[s:s+32]%256)
    ids=torch.from_numpy(np.concatenate(parts).astype(np.int64));y=torch.roll(ids,-1);losses=[None,None];walls=[None,None]
    for k in ((i+seed)%2,(i+seed+1)%2):
        t=time.perf_counter();net=nets[k];net.zero_grad(set_to_none=True);h=net.hidden(ids,cu,32,num_passes=2+i%2);loss=train.ChunkedCE.apply(h,net.lm_head.weight,y,mask,17,buf[k]);loss.backward();net.lm_head.weight.grad=buf[k];opts[k].step(.01,.004);walls[k]=time.perf_counter()-t;losses[k]=float(loss.detach())
    gd=[delta(p.grad,q.grad) for p,q in zip(nets[0].parameters(),nets[1].parameters())];pd=[delta(p.detach(),q.detach()) for p,q in zip(nets[0].parameters(),nets[1].parameters())]
    rows.append(dict(step=i+1,walls=walls,losses=losses,grad_tensors_differ=sum(x['count']>0 for x in gd),parameter_tensors_differ=sum(x['count']>0 for x in pd),max_parameter_delta=max(x['maximum'] for x in pd),optimizer_equal=eql(opts[0].state_dict(),opts[1].state_dict())))
print(json.dumps(dict(seed=seed,fixtures=fixtures,steps=rows,ratio=median(r['walls'][0]/r['walls'][1] for r in rows)),indent=2))
