"""Run from outside both exports: check.py OWNER PATCHED_TRAIN SEED."""
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch

owner, patched = map(Path, sys.argv[1:3])
seed = int(sys.argv[3])
for path, digest in [(owner/'train.py', 'cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'), (owner/'model.py', 'e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'), (patched, '03348a7fb2e7c9645afb9e11e31f9ed7c61e5d0873eb829b701d8722e64abeb3')]:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
sys.path.insert(0, str(owner.resolve()))
import train
spec = importlib.util.spec_from_file_location('fixed_train', patched)
fixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed)
torch.set_num_threads(1)
torch.manual_seed(seed)
M = train.M

def equal(a, b):
    if torch.is_tensor(a):
        assert a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a: equal(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b): equal(x, y)
    else:
        assert a == b

def pair(i, fn):
    times, values = [None]*2, [None]*2
    for k in [(seed+i)%2, (seed+i+1)%2]:
        t = perf_counter(); values[k] = fn(k); times[k] = perf_counter()-t
    equal(*values)
    return times

from contextlib import ExitStack
from unittest.mock import patch

class StopRow(Exception): pass
class One:
    def put(self,v): self.v=v; raise StopRow
    def get(self): return self.v

# Run one actual producer iteration without a daemon. CPU clones stand in for
# pin allocation/copy and for transfers. Not a measurement of DMA or CUDA waits.
raw_empty=torch.empty
def empty(*a,**kw):
    kw.pop('pin_memory',None);return raw_empty(*a,**kw)
def transfer(x, device, **kw):
    assert device=='cpu' and kw=={'non_blocking':True};return x.clone()
def loaders(src,T,B,rank,world):
    with patch('threading.Thread.start',lambda self:None):
        out=[mod.Loader(src,T,B,rank,world,seed) for mod in (train,fixed)]
    for ld in out:ld.q=One()
    return out

def delivery(ld,k,i):
    ld.step=i
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(torch.Tensor,'pin_memory',lambda x:x.clone()));ctx.enter_context(patch.object(torch,'empty',empty))
        try:ld._run()
        except StopRow:pass
        with patch.object(torch.Tensor,'to',transfer): values=ld.next('cpu')
    if k:
        ids,y,cu,mx=values
        assert y.data_ptr()==ids.data_ptr()+ids.element_size() and y.is_contiguous() and ids.is_contiguous()
    else:
        ids,cu,mx=values;y=torch.roll(ids,-1)
    return ids,y,cu,mx,ld.uniq

src=np.memmap('/data/train/tokens.bin',dtype=np.uint32,mode='r'); batches=[]
for T,B,rank,world in [(1,8,0,8),(32,16,7,8),(16384,16,0,8),(32768,8,7,8)]:
    ls=loaders(src,T,B,rank,world); times=[]
    for i in range(14):
        row=pair(i,lambda k:delivery(ls[k],k,i))
        if i>=2:times.append(row)
    batches.append(dict(T=T,B=B,rank=rank,seconds=times,ratio=median(a/b for a,b in times)))

# Reduced train-derived stream. Keep actual loader and exact flattened wrap.
small=np.array(src[:262144]%256,dtype=np.uint32); ls=loaders(small,32,2,0,1)
cfg=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
nets=[M.Inkling2Mini(cfg) for _ in range(2)];nets[0].init_weights(seed);nets[1].load_state_dict(nets[0].state_dict());opts=[train.MuonH(n) for n in nets];buf=[torch.empty_like(n.lm_head.weight) for n in nets];mask=torch.ones(64);mask[31::32]=0
steps=[]
for i in range(8):
    def update(k):
        ids,y,cu,mx,_=delivery(ls[k],k,i);net=nets[k];net.zero_grad(set_to_none=True);h=net.hidden(ids,cu,mx,num_passes=2+i%2);loss=train.ChunkedCE.apply(h,net.lm_head.weight,y,mask,17,buf[k]);loss.backward();net.lm_head.weight.grad=buf[k];opts[k].step(.01,.004);return loss.detach()
    steps.append(pair(i,update));equal(nets[0].state_dict(),nets[1].state_dict());equal(opts[0].state_dict(),opts[1].state_dict());equal([p.grad for p in nets[0].parameters()],[p.grad for p in nets[1].parameters()])
print(json.dumps(dict(seed=seed,delivery=batches,steps=steps,step_ratio=median(a/b for a,b in steps))))
