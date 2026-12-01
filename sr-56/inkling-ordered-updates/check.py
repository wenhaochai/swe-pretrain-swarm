"""Replay both message mixers and a reference sham through the owner's optimizer."""
import hashlib
import importlib.util
import itertools
import json
import sys
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

owner, source = [Path(p).resolve() for p in sys.argv[1:3]]
seed = int(sys.argv[3])
for p, h in [(source, '3a9583771cd5d1c7d449808b4e9668efa475dc6b0ce530925ffd25a313dd8236'),
             (owner/'model.py', 'e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'),
             (owner/'train.py', 'cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5')]:
    assert hashlib.sha256(p.read_bytes()).hexdigest() == h
sys.path.insert(0, str(owner))
import train

def load(name, p):
    spec = importlib.util.spec_from_file_location(name, p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

M = train.M
candidate = load('ordered', source).message_attn_res_all
mods = [M, load('candidate_model', owner/'model.py'), load('sham_model', owner/'model.py')]
mods[1].message_attn_res_all = candidate
cfg = dict(M.CONFIG, vocab=256, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=16,
           d_rel=8, rel_extent=32, layers=12, loop_start=3, loop_end=9,
           n_layers_per_attn_res_block=3, checkpoint_loop=True)
torch.set_num_threads(1)
torch.manual_seed(seed)
nets = [m.Inkling2Mini(cfg) for m in mods]
nets[0].init_weights(seed)
for net in nets[1:]:
    net.load_state_dict(nets[0].state_dict())
opts = [train.MuonH(net) for net in nets]
bufs = [torch.empty_like(net.lm_head.weight) for net in nets]

def same(a,b):
    if torch.is_tensor(a):
        return a.dtype == b.dtype and torch.equal(a,b)
    if isinstance(a,dict):
        return a.keys() == b.keys() and all(same(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        return len(a) == len(b) and all(same(v,w) for v,w in zip(a,b))
    return a == b

rng = np.random.default_rng(seed)
src = np.memmap('/data/train/tokens.bin', np.uint32, 'r')
offs = np.load('/data/train/offsets.npy', allow_pickle=False)
mask = torch.ones(64); mask[31::32] = 0
cu = torch.tensor([0,32,64],dtype=torch.int32)
orders = list(itertools.permutations(range(3)))
rows = []
# Trace one untimed real forward in each arm to verify it uses two source states.
for k,mod in enumerate(mods):
    fn = mod.message_attn_res_all
    seen = []
    def trace(blocks,h,q,eps):
        seen.append(len(blocks)+1)
        return fn(blocks,h,q,eps)
    mod.message_attn_res_all = trace
    try:
        with torch.no_grad():
            nets[k].hidden(torch.arange(64),cu,32,num_passes=3)
        assert seen == [2,2]
    finally:
        mod.message_attn_res_all = fn
for step in range(14):
    parts=[]
    while len(parts)<2:
        a,b=offs[rng.integers(len(offs))]
        if b-a<32: continue
        s=rng.integers(a,b-31); parts.append(src[s:s+32]%256)
    x=torch.tensor(np.concatenate(parts).astype(np.int64)); y=x.roll(-1)
    walls=[None]*3; losses=[None]*3; order=orders[(step+seed)%6]
    for k in order:
        m=nets[k]; t=time.perf_counter(); m.zero_grad(set_to_none=True)
        h=m.hidden(x,cu,32,num_passes=2+step%2)
        loss=train.ChunkedCE.apply(h,m.lm_head.weight,y,mask,17,bufs[k]); loss.backward()
        m.lm_head.weight.grad=bufs[k]; opts[k].step(.01,.004)
        walls[k]=time.perf_counter()-t; losses[k]=loss.item()
    for k in (1,2):
        assert losses[0]==losses[k] and same(nets[0].state_dict(),nets[k].state_dict())
        assert same([p.grad for p in nets[0].parameters()],[p.grad for p in nets[k].parameters()])
        assert same(opts[0].state_dict(),opts[k].state_dict())
    rows.append(dict(order=order,walls=walls,loss=losses[0]))
print(json.dumps(dict(seed=seed,rows=rows,ratios=[median(r['walls'][0]/r['walls'][k] for r in rows[2:]) for k in (1,2)]),indent=2))
