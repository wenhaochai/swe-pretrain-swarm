import argparse
import copy
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('patched',type=Path);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
sys.path[:0]=[str(a.source.resolve()),str(Path(__file__).resolve().parent)]
import hashlib
assert hashlib.sha256((a.source/'train.py').read_bytes()).hexdigest()=='cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'
assert hashlib.sha256((a.source/'model.py').read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
import train
M=train.M;torch.set_num_threads(1);torch.manual_seed(a.seed)
import importlib.util
assert hashlib.sha256(a.patched.read_bytes()).hexdigest()=='573e2eaad67ca6047ec5c3bbaf4efeb897e98f02fd8dd8cf5a62182b94ad70af'
spec=importlib.util.spec_from_file_location('planned_train',a.patched); planned=importlib.util.module_from_spec(spec);spec.loader.exec_module(planned)
from inspect import unwrap
assert 'plan' in unwrap(planned.MuonH.step).__code__.co_names and 'plan' not in unwrap(train.MuonH.step).__code__.co_names
def equal(x,y):
    if isinstance(x,dict):
        assert x.keys()==y.keys()
        for k in x:equal(x[k],y[k])
    elif isinstance(x,(tuple,list)):
        assert len(x)==len(y)
        for i,j in zip(x,y):equal(i,j)
    elif torch.is_tensor(x):assert torch.equal(x,y)
    else:assert x==y

def order(i):return (0,1) if (a.seed+i)%2==0 else (1,0)
def timing(rows):return dict(seconds=rows,ratio=median(x/y for x,y in rows))

def replay():
    c=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
    base=M.Inkling2Mini(c);base.init_weights(a.seed);candidate=M.Inkling2Mini(c);candidate.load_state_dict(base.state_dict());nets=[base,candidate];opts=[train.MuonH(base),planned.MuonH(candidate)]
    # Include parameter stack copies in this timing, not gradient-update stacks or NS.
    def stacks(k):
        opt=opts[k]
        if k:return [torch.stack(oriented) for idx,ps,tr,oriented in opt.plan]
        out=[]
        for idx in opt.groups.values():
            ps=[opt.muon[i] for i in idx];tr=[p.shape[0]>p.shape[1] for p in ps]
            out.append(torch.stack([p.mT if t else p for p,t in zip(ps,tr)]))
        return out
    helper=[]
    with torch.no_grad():
        for i in range(34):
            row=[None,None];outputs=[None,None]
            for k in order(i):
                t=perf_counter();outputs[k]=stacks(k);row[k]=perf_counter()-t
            equal(*outputs)
            if i>=2:helper.append(row)
    reload_delta=False
    tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy');rng=np.random.default_rng(a.seed);cu=torch.tensor([0,32,64],dtype=torch.int32);losses=[];wall=[]
    for i in range(8):
        if i==4:
            # Restore an earlier snapshot in place after parameters have changed.
            reload_delta=any(not torch.equal(v,saved[0][name]) for name,v in base.state_dict().items())
            assert reload_delta
            for net,opt in zip(nets,opts):net.load_state_dict(saved[0]);opt.load_state_dict(copy.deepcopy(saved[1]))
            with torch.no_grad():equal(stacks(0),stacks(1))
        docs=[]
        while len(docs)<2:
            lo,hi=off[rng.integers(len(off))];
            if hi-lo<33:continue
            s=rng.integers(lo,hi-32);docs.append(np.array(tok[s:s+33]%256,dtype=np.int64))
        b=torch.from_numpy(np.stack(docs));row=[None,None];pair=[None,None]; hidden=[None,None];stats=[None,None]
        for k in order(i):
            net=nets[k];t=perf_counter();h=net.hidden(b[:,:-1].reshape(-1),cu,32,num_passes=(2,3)[i%2]);loss=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),b[:,1:].reshape(-1));loss.backward();stats[k]=opts[k].step(.01,.004);net.zero_grad(set_to_none=True);row[k]=perf_counter()-t;pair[k]=loss.item();hidden[k]=h.detach()
        assert all(p.grad is None for n in nets for p in n.parameters());equal(*stats);equal(hidden[0],hidden[1]);equal([p.grad for p in nets[0].parameters()],[p.grad for p in nets[1].parameters()]);assert pair[0]==pair[1];equal(nets[0].state_dict(),nets[1].state_dict());equal(opts[0].state_dict(),opts[1].state_dict());losses.append(pair[0]);wall.append(row)
        if i==1:saved=(copy.deepcopy(base.state_dict()),copy.deepcopy(opts[0].state_dict()))
    return dict(losses=losses,parameters=len(tuple(base.parameters())),stack=timing(helper),reload_delta=reload_delta,step=timing(wall))

print(json.dumps(dict(seed=a.seed,**replay())))
