"""Matched scratch updates; substitute exactly one line in the owner's MuonH.step."""
import copy
import hashlib
import inspect
from pathlib import Path
import statistics
import sys
import textwrap
import time

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here), str(here.parent/'inkling-active-rows'), sys.argv[1], '/task']
from nesterov import directions
from update_bench import update
import model as M
import train as T


def exact(a,b):
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and torch.equal(a,b)
    elif isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a: exact(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for u,v in zip(a,b): exact(u,v)
    else: assert a==b


def main():
    torch.set_num_threads(1); rng=np.random.default_rng(5470)
    assert hashlib.sha256(Path(T.__file__).read_bytes()).hexdigest()=='cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'
    ref='torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))'
    src=textwrap.dedent(inspect.getsource(T.MuonH.step)); assert src.count(ref)==1
    ns=dict(vars(T),directions=directions); exec(src.replace(ref,'directions(g, self.buf, self.m)'),ns)
    candidate=type('Candidate',(T.MuonH,),{'step':ns['step']})
    c=dict(M.CONFIG,vocab=512,hidden=48,inter=96,heads=4,kv_heads=2,head_dim=12,layers=7,
           loop_start=2,loop_end=6,loop_num_passes=2,n_layers_per_attn_res_block=2,
           d_rel=8,rel_extent=32,sliding_window_size=32,log_scaling_n_floor=8,loop_gate_rank=8)
    m=M.Inkling2Mini(c); m.init_weights(5470); models=[m,copy.deepcopy(m)]
    opts=[T.MuonH(m),candidate(models[1])]; times=[[],[]]
    for step in range(16):
        windows=[rng.integers(0,192,64),rng.integers(128,480,64)]; loss={}
        for j in (step%2,1-step%2):
            start=time.perf_counter(); loss[j]=update(models[j],opts[j],windows,False)
            if step>=4:times[j].append(time.perf_counter()-start)
        assert np.isfinite(loss[0]).all() and loss[0]==loss[1]
        exact(models[0].state_dict(),models[1].state_dict()); exact(opts[0].state_dict(),opts[1].state_dict())
    print('all 32 rank losses, model states and optimizer states matched; last',loss[0],
          'median steps/s',[1/statistics.median(x) for x in times], 'wins',sum(x>y for x,y in zip(*times)),
          'paired ratio',statistics.median(x/y for x,y in zip(*times)),flush=True)


if __name__=='__main__':main()
