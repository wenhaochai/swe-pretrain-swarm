import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter, sleep
import numpy as np
import torch
from torch import nn

p=argparse.ArgumentParser()
p.add_argument('trainer',type=Path)
p.add_argument('patched',type=Path)
p.add_argument('--seed',type=int,required=True)
a=p.parse_args()
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here),str(here.parent/'direct-slot-targets'),str(a.trainer.resolve())]
from ready_wait import ReadyWait
import train

def measured_module(path,name):
    src=path.read_text()
    old='        item = self.q.get()\n'
    assert src.count(old)==1
    # The reference (off) uses the original expression, not a timed no-op.
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
    exec(compile(src.replace(old,'        item = self.ready_wait.get(self.q)\n'),str(path), 'exec'),mod.__dict__)
    return mod

ref=measured_module(a.trainer/'train.py','observed_reference')
cand=measured_module(a.patched,'observed_candidate')
assert 'fill_targets' in cand.StageLoader._run.__code__.co_names
assert 'build_dense_targets' in ref.StageLoader._run.__code__.co_names
rng=np.random.default_rng(a.seed);torch.set_num_threads(1)
t,b=32768,8
toks=rng.integers(0,2048,12*t,np.uint16);cats=rng.integers(0,9,len(toks),np.uint8)
bins=[]
for j in range(5*b+1):
    seg=[];rem=int(rng.integers(t//2,t+1))
    while rem:
        n=min(rem,int(rng.integers(64,t//2)));lo=int(rng.integers(len(toks)-n));rem-=n
        seg.append((j if len(seg)%3 else -1,lo,lo+n,min(n,int(rng.integers(0,48)))))
    bins.append(seg)
cost=np.array([sum(s[2]-s[1] for s in seg)/t for seg in bins]);cpu=torch.device('cpu')
def loader(module):
    obj=module.StageLoader(toks,cats,t,b,2,8,a.seed,1,2,8,{},lambda T,ep:(bins,[0,len(bins)],cost),autostart=False)
    obj.ready_wait=ReadyWait();obj.start();return obj

def replay(module):
    torch.manual_seed(a.seed)
    net=nn.Sequential(nn.Embedding(64,24),nn.Linear(24,64));opt=torch.optim.AdamW(net.parameters());losses=[];h=hashlib.sha256();l=loader(module)
    try:
        for _ in range(8):
            batch=l.next(cpu)
            for field in batch:
                h.update(field.numpy().tobytes() if isinstance(field,torch.Tensor) else str(field).encode())
            ids,cu,mx,pos,dk,tgt,cat,val=batch
            idx=torch.nonzero(val).flatten()[::8];assert idx.numel()>0
            w=(cat[idx].float()+1)/10
            ce=nn.functional.cross_entropy(net(ids[idx]%64),tgt[idx]%64,reduction='none');loss=(w*ce).sum()/w.sum()
            opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
    finally:l.stop()
    return dict(batches=h.hexdigest(),losses=losses,weights=hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in net.parameters())).hexdigest())
rr=[replay(module) for module in (train,ref,cand)];assert rr[0]==rr[1]==rr[2]

def timed(module,pace):
    l=loader(module)
    try:
        for _ in range(12):l.next(cpu)
        l.ready_wait.reset();start=perf_counter()
        for _ in range(80):
            if pace:sleep(pace)
            l.next(cpu)
        wall=perf_counter()-start; stats=l.ready_wait.report();assert stats['calls']==(0 if module==train else 80)
        return dict(wall=wall,**stats)
    finally:l.stop()

def pair(mods,pace):
    pairs=[]
    for i in range(6):
        row=[None,None]
        for arm in ((0,1) if (a.seed+i)%2==0 else (1,0)):row[arm]=timed(mods[arm],pace)
        pairs.append(row)
    return dict(pairs=pairs,ratio=median(r['wall']/c['wall'] for r,c in pairs),get_ms=[median(pair[k]['get_seconds']*1000/80 for pair in pairs) for k in range(2)])
print(json.dumps(dict(seed=a.seed,replay=rr[0],probe_off_on=pair((train,ref),0),busy=pair((ref,cand),0),paced=pair((ref,cand),.002))))
