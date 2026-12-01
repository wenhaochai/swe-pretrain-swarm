import argparse
import copy
import inspect
import json
from pathlib import Path
from statistics import median
import sys
import textwrap
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--seed',type=int,required=True);p.add_argument('--phase',choices=['stock','replay'],required=True);a=p.parse_args()
sys.path[:0]=[str(a.source.resolve()),str(Path(__file__).resolve().parent)]
from nesterov import directions
import train
M=train.M;torch.set_num_threads(1);torch.manual_seed(a.seed)
old='torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))'
src=textwrap.dedent(inspect.getsource(train.MuonH.step));assert src.count(old)==1
ns=dict(vars(train),directions=directions);exec(src.replace(old,'directions(g, self.buf, self.m)'),ns)
class Candidate(train.MuonH):
    step=ns['step']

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

def stock():
    net=M.Inkling2Mini(dict(M.CONFIG,vocab=256));net.init_weights(a.seed);opts=[train.MuonH(net),Candidate(copy.deepcopy(net))]
    g=[torch.randn_like(p) for p in opts[0].muon];buf=[torch.randn_like(p) for p in g];before=[z.clone() for z in g+buf];nbytes=sum(p.numel()*p.element_size() for p in g)
    f=(lambda:torch._foreach_add(g,torch._foreach_mul(buf,.95)),lambda:directions(g,buf,.95));u,v=[fn() for fn in f];equal(u,v)
    assert all(torch.equal(x.view(torch.uint8),y.view(torch.uint8)) for x,y in zip(u,v));assert not ({x.data_ptr() for x in g+buf}&{x.data_ptr() for x in v});equal(g+buf,before);del u,v,before
    help_rows=[];phase_rows=[]
    for i in range(9):
        row=[None,None]
        for k in order(i):
            t=perf_counter();z=f[k]();del z;row[k]=perf_counter()-t
        if i:help_rows.append(row)
    del f,g,buf
    class End(Exception):pass
    def wait(group):
        if group=='head':raise End
        assert group=='muon'
    for i in range(9):
        for x,y in zip(opts[0].muon,opts[1].muon):x.grad=torch.randn_like(x);y.grad=x.grad.clone()
        row=[None,None]
        for k in order(i):
            t=perf_counter()
            try:opts[k].step(.01,.004,wait)
            except End:row[k]=perf_counter()-t
            else:raise AssertionError('missing group boundary')
        if i:phase_rows.append(row)
        equal(opts[0].buf,opts[1].buf);equal(opts[0].muon,opts[1].muon);equal([p.grad for p in opts[0].muon],[p.grad for p in opts[1].muon])
    return dict(direction_bytes=nbytes,matrices=len(opts[0].muon),helper=timing(help_rows),matrix_phase=timing(phase_rows))

def replay():
    c=dict(M.CONFIG,vocab=256,hidden=64,inter=96,layers=6,heads=4,kv_heads=2,head_dim=16,d_rel=8,rel_extent=32,loop_start=2,loop_end=4,n_layers_per_attn_res_block=2,checkpoint_loop=True)
    base=M.Inkling2Mini(c);base.init_weights(a.seed);nets=[base,copy.deepcopy(base)];opts=[cl(n) for cl,n in zip((train.MuonH,Candidate),nets)]
    tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy');rng=np.random.default_rng(a.seed);cu=torch.tensor([0,32,64],dtype=torch.int32);losses=[];wall=[]
    for i in range(8):
        docs=[]
        while len(docs)<2:
            lo,hi=off[rng.integers(len(off))];
            if hi-lo<33:continue
            s=rng.integers(lo,hi-32);docs.append(np.array(tok[s:s+33]%256,dtype=np.int64))
        b=torch.from_numpy(np.stack(docs));row=[None,None];pair=[None,None]
        for k in order(i):
            net=nets[k];t=perf_counter();net.zero_grad(set_to_none=True);h=net.hidden(b[:,:-1].reshape(-1),cu,32);loss=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),b[:,1:].reshape(-1));loss.backward();opts[k].step(.01,.004);row[k]=perf_counter()-t;pair[k]=loss.item()
        assert pair[0]==pair[1];equal(nets[0].state_dict(),nets[1].state_dict());equal(opts[0].state_dict(),opts[1].state_dict());losses.append(pair[0]);wall.append(row)
    return dict(losses=losses,step=timing(wall))
print(json.dumps(dict(seed=a.seed,phase=a.phase,**(stock() if a.phase=='stock' else replay()))))
