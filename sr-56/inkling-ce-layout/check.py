"""Compare transposed BF16 backing storage to the owner's full BF16 logit gradient."""
import hashlib, importlib.util, json, sys, time
from pathlib import Path
from statistics import median
import numpy as np
import torch
owner, patched = map(Path,sys.argv[1:3]); seed=int(sys.argv[3]);torch.manual_seed(seed);torch.set_num_threads(1)
for path,digest in [(owner/'train.py','cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'),(owner/'model.py','e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'),(patched,'4a95fd463c1c21fffd342ccf40abc28ce5c5d200ee56779b4cedee76879f91a7')]:assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
sys.path.insert(0,str(owner.resolve()));import train
spec=importlib.util.spec_from_file_location('candidate',patched);cand=importlib.util.module_from_spec(spec);spec.loader.exec_module(cand);mods=[train,cand];assert train.ChunkedCE is not cand.ChunkedCE

def diff(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape
    return dict(count=int((a!=b).sum()),maximum=float((a.detach().float()-b.detach().float()).abs().max()))

def same(a,b):
    if torch.is_tensor(a):return a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b

fixtures=[]
for n,v,c,empty in [(32,256,32,False),(65,256,17,True),(65,256,17,False),(257,4096,64,False),(512,8192,64,False)]:
    x=torch.randn(n,64).bfloat16();w=torch.randn(v,64);t=torch.randint(v,(n,));mask=torch.rand(n);mask[::8]=0
    if empty:mask.zero_()
    outs=[]
    for mod in mods:
        h=x.clone().requires_grad_();buf=torch.full_like(w,float('nan'));loss=mod.ChunkedCE.apply(h,w,t,mask,c,buf);loss.backward();assert torch.isfinite(buf).all();outs.append((loss,h.grad,buf))
    ds=[diff(a,b) for a,b in zip(*outs)];assert not ds[0]['count'];assert not empty or not any(d['count'] for d in ds);banks=[]
    for ii in range(8):
        tt=[None,None]
        for k in ((seed+ii)%2,(seed+ii+1)%2):
            h=x.clone().requires_grad_();buf=torch.empty_like(w);start=time.perf_counter();z=mods[k].ChunkedCE.apply(h,w,t,mask,c,buf);z.backward();tt[k]=time.perf_counter()-start
        if ii>=2:banks.append(tt)
    fixtures.append(dict(times=banks,paired_ratio=median(a/b for a,b in banks),n=n,v=v,chunk=c,empty=empty,loss=ds[0],hidden=ds[1],head=ds[2]))
M=train.M; cfg=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
nets=[M.Inkling2Mini(cfg) for _ in mods];nets[0].init_weights(seed);nets[1].load_state_dict(nets[0].state_dict());opts=[train.MuonH(n) for n in nets];buf=[torch.empty_like(n.lm_head.weight) for n in nets]
rng=np.random.default_rng(seed);src=np.memmap('/data/train/tokens.bin',np.uint32,'r');offs=np.load('/data/train/offsets.npy',allow_pickle=False);cu=torch.tensor([0,32,64],dtype=torch.int32);mask=torch.ones(64);mask[31::32]=0;rows=[]
for i in range(8):
    parts=[]
    while len(parts)<2:
        lo,hi=offs[rng.integers(len(offs))];
        if hi-lo<32:continue
        s=rng.integers(lo,hi-31);parts.append(src[s:s+32]%256)
    ids=torch.from_numpy(np.concatenate(parts).astype(np.int64));y=ids.roll(-1);walls=[None,None];losses=[None,None];heads=[None,None]
    for k in ((seed+i)%2,(seed+i+1)%2):
        t=time.perf_counter();net=nets[k];net.zero_grad(set_to_none=True);h=net.hidden(ids,cu,32,num_passes=2+i%2);loss=mods[k].ChunkedCE.apply(h,net.lm_head.weight,y,mask,17,buf[k]);loss.backward();net.lm_head.weight.grad=buf[k];heads[k]=buf[k].clone();opts[k].step(.01,.004);walls[k]=time.perf_counter()-t;losses[k]=loss.item()
    pd=[diff(a,b) for a,b in zip(nets[0].parameters(),nets[1].parameters())];rows.append(dict(step=i+1,losses=losses,head_before_clip=diff(*heads),param_tensors_differ=sum(d['count']>0 for d in pd),max_param_delta=max(d['maximum'] for d in pd),gradients_equal=same([p.grad for p in nets[0].parameters()],[p.grad for p in nets[1].parameters()]),optimizer_equal=same(opts[0].state_dict(),opts[1].state_dict()),walls=walls))
print(json.dumps(dict(seed=seed,fixtures=fixtures,steps=rows,paired_wall_ratio=median(r['walls'][0]/r['walls'][1] for r in rows)),indent=2))
