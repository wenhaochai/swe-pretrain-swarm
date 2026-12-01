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

p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('patched',type=Path);p.add_argument('--seed',type=int,required=True);a=p.parse_args()
sys.path[:0]=[str(a.source.resolve()),str(Path(__file__).resolve().parent)]
import importlib.util
import hashlib
assert hashlib.sha256((a.source/'train.py').read_bytes()).hexdigest()=='cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'
assert hashlib.sha256((a.source/'model.py').read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
import train
M=train.M;torch.set_num_threads(1);torch.manual_seed(a.seed)
assert hashlib.sha256(a.patched.read_bytes()).hexdigest()=='a5150837b5db22242a4a6fd7e475686174995a84f01bffcc26237cb7ee28050f'
spec=importlib.util.spec_from_file_location('indexed_owner',a.patched);alt=importlib.util.module_from_spec(spec);sys.modules[spec.name]=alt;spec.loader.exec_module(alt)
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
    base=M.Inkling2Mini(c);base.init_weights(a.seed);candidate=alt.Inkling2Mini(c);candidate.load_state_dict(base.state_dict());nets=[base,candidate];opts=[train.MuonH(n) for n in nets]
    tok=np.memmap('/data/train/tokens.bin',np.uint32,'r');off=np.load('/data/train/offsets.npy');rng=np.random.default_rng(a.seed);cu=torch.tensor([0,32,64],dtype=torch.int32);losses=[];wall=[]
    for i in range(8):
        docs=[]
        while len(docs)<2:
            lo,hi=off[rng.integers(len(off))];
            if hi-lo<33:continue
            s=rng.integers(lo,hi-32);docs.append(np.array(tok[s:s+33]%256,dtype=np.int64))
        b=torch.from_numpy(np.stack(docs));row=[None,None];pair=[None,None]; hidden=[None,None]
        for k in order(i):
            net=nets[k];t=perf_counter();net.zero_grad(set_to_none=True);h=net.hidden(b[:,:-1].reshape(-1),cu,32,num_passes=(2,3)[i%2]);loss=F.cross_entropy(F.linear(h,net.lm_head.weight.bfloat16()).float(),b[:,1:].reshape(-1));loss.backward();opts[k].step(.01,.004);row[k]=perf_counter()-t;pair[k]=loss.item();hidden[k]=h.detach()
        equal(hidden[0],hidden[1]);equal([p.grad for p in nets[0].parameters()],[p.grad for p in nets[1].parameters()]);assert pair[0]==pair[1];equal(nets[0].state_dict(),nets[1].state_dict());equal(opts[0].state_dict(),opts[1].state_dict());losses.append(pair[0]);wall.append(row)
    return dict(losses=losses,step=timing(wall))

def traversal():
    layers=torch.nn.ModuleList(torch.nn.Identity() for _ in range(12))
    def ref():
        found=[]
        for blk in layers[:3]:found.append(blk)
        for blk in layers[3:9]:found.append(blk)
        for _ in range(2):
            for li,blk in enumerate(layers[3:9]):found.append(blk)
        for blk in layers[9:]:found.append(blk)
        return found
    def indexed():
        found=[]
        for idx in range(3):found.append(layers[idx])
        for idx in range(3,9):found.append(layers[idx])
        for _ in range(2):
            for li,idx in enumerate(range(3,9)):found.append(layers[idx])
        for idx in range(9,len(layers)):found.append(layers[idx])
        return found
    assert ref()==indexed(); rows=[]
    for i in range(10):
        pair=[None,None]
        for k in order(i):
            f=(ref,indexed)[k];t=perf_counter()
            for j in range(256):f()
            pair[k]=(perf_counter()-t)/256
        if i>=2:rows.append(pair)
    return timing(rows)
print(json.dumps(dict(seed=a.seed,traversal=traversal(),replay=replay())))
