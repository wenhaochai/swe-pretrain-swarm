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

from itertools import permutations
from unittest.mock import patch

class StopRow(Exception): pass
class One:
    def put(self,x): self.v=x; raise StopRow
    def get(self): return self.v

raw_to=torch.Tensor.to
raw_empty=torch.empty
def transfer(x,*args,**kw):
    if args==('cpu',) and kw=={'non_blocking':True}:return x.clone()
    return raw_to(x,*args,**kw)
def empty(*args,**kw):
    kw.pop('pin_memory',None);return raw_empty(*args,**kw)

# Distinct owner loaders for the sham labels. All four labels see identical input.
mods=(train,fixed,train,train)
def full(ld,i,k):
    ld.step=i
    try:ld._run()
    except StopRow:pass
    vals=ld.next('cpu')
    if k==1:ids,y,cu,mx=vals
    else:ids,cu,mx=vals;y=torch.roll(ids,-1)
    return ids,y,cu,mx,ld.uniq

def stage(flat,k):
    if k!=1:
        ids=flat.pin_memory().to('cpu',non_blocking=True);return ids,torch.roll(ids,-1)
    host=torch.empty(flat.numel()+1,dtype=flat.dtype,pin_memory=True);host[:-1].copy_(flat);host[-1:].copy_(host[:1]);q=host.to('cpu',non_blocking=True);return q[:-1],q[1:]

def measured(fn,orders):
    times=[]
    for i,order in enumerate(orders):
        row=[None]*4;out=[None]*4
        for k in order:
            t=perf_counter();out[k]=fn(k,i);row[k]=perf_counter()-t
        for v in out[1:]:equal(out[0],v)
        if i>=4:times.append(row)
    return dict(seconds=times,mixed=median(x[0]/x[1] for x in times),sham=median(x[2]/x[3] for x in times),mixed_us=1e6*median(x[0]-x[1] for x in times),sham_us=1e6*median(x[2]-x[3] for x in times))

raw=np.memmap('/data/train/tokens.bin',np.uint32,'r');rng=np.random.default_rng(seed)
n=1<<20;start=int(rng.integers(0,len(raw)-n+1));src=raw[start:start+n].copy();rows=[]
with patch('threading.Thread.start',lambda self:None),patch.object(torch.Tensor,'pin_memory',lambda self:self.clone()),patch.object(torch.Tensor,'to',transfer),patch.object(torch,'empty',empty):
    for T,B,rank in [(32,16,7),(16384,16,0),(32768,8,7)]:
        loaders=[mod.Loader(src,T,B,rank,8,seed) for mod in mods];
        for ld in loaders:ld.q=One()
        ls=list(permutations(range(4)));rng.shuffle(ls);orders=ls[:4]+ls # 4 warm-ups, every measured order once
        flat=torch.from_numpy(src[:T*(B//8)].astype(np.int64));rows.append(dict(T=T,B=B,rank=rank,stage=measured(lambda k,i:stage(flat,k),orders),full=measured(lambda k,i:full(loaders[k],i,k),orders)))
print(json.dumps(dict(seed=seed,rows=rows)))
