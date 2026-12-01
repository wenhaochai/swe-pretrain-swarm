"""Attribute synchronized one-thread CPU update time; never use host timestamps this way on CUDA."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,sys.argv[1]);import model as M,optim
from bounded_ce import bounded_ce

seed=5326;torch.set_num_threads(1);data=np.memmap('/data/train/tokens.bin',np.uint32,'r')
offsets=np.random.default_rng(seed).integers(len(data)-258+1,size=6)
c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)

def digest(state):
    d=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):d.update(v.detach().contiguous().numpy().tobytes())
        elif isinstance(v,dict):
            for k in v:d.update(repr(k).encode());visit(v[k])
        elif isinstance(v,(list,tuple)):
            for x in v:visit(x)
        else:d.update(repr(v).encode())
    visit(state);return d.hexdigest()

def trajectory(T,profile):
    torch.manual_seed(seed);m=M.Inkling2Mini(c);m.init_weights(seed);opt=optim.MuonH(m);losses=[];totals=np.zeros((4,2))
    for i,o in enumerate(offsets):
        ids=torch.from_numpy(data[o:o+T].astype(np.int64))[None];cu,mx=M.doc_boundaries(ids);marks={}
        def mark(name):marks[name]=(time.perf_counter(),time.process_time())
        if profile:mark('start')
        m.zero_grad(set_to_none=True);h=m.hidden(ids.flatten(),cu,mx);l=bounded_ce(h[:-1],m.lm_head.weight,ids.flatten()[1:],0,share_cast=False);l.backward()
        if profile:
            opt.step(.006,.002,mark);mark('end');assert list(marks)==['start','muon','head','adam','end']
            if i>=2:totals+=np.diff(np.array(list(marks.values())),axis=0)
        else:opt.step(.006,.002)
        losses.append(l.item())
    return losses,digest((m.state_dict(),opt.state_dict())),totals

for T in (64,258):
    a=trajectory(T,True);b=trajectory(T,False);assert a[:2]==b[:2]
    print(json.dumps(dict(T=T,steps=4,segments=['forward_backward_and_entry','muon','head','adam'],wall_s=a[2][:,0].tolist(),cpu_s=a[2][:,1].tolist(),muon_fraction=(a[2][1]/a[2].sum(axis=0)).tolist(),digest=a[1])),flush=True)
