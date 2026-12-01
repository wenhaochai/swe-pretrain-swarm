"""Stock Inkling Muon matrix-phase timing, excluding both Adam groups."""
import argparse
import copy
import sys
import types
from pathlib import Path
from statistics import median
from time import perf_counter, process_time
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from matrix_norm_update import norm_preserving_scratch
p = argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--seed', type=int, default=56); a = p.parse_args()
sys.path.insert(0,str(Path(a.source).resolve())); import train
torch.set_num_threads(1); torch.manual_seed(a.seed)
# Only the vocabulary is reduced: the head and embedding are not part of the timed group.
base = train.M.Inkling2Mini(dict(train.M.CONFIG, vocab=256)); base.init_weights(a.seed)
nets = (base, copy.deepcopy(base)); opts = [train.MuonH(z) for z in nets]
raw = train.MuonH.step.__wrapped__
new = types.FunctionType(raw.__code__, dict(raw.__globals__,norm_preserving=norm_preserving_scratch),raw.__name__,raw.__defaults__,raw.__closure__)
steps = [torch.no_grad()(f) for f in (raw,new)]
class EndOfGroup(Exception): pass

def boundary(group):
    if group == 'head':raise EndOfGroup
    assert group == 'muon'

print('matrices',len(opts[0].muon),'parameters',sum(t.numel() for t in opts[0].muon),'groups',{str(k):len(v) for k,v in opts[0].groups.items()},flush=True)
wall=[[],[]]; cpu=[[],[]]
for r in range(9):
    for p0,p1 in zip(opts[0].muon,opts[1].muon):
        g=torch.randn_like(p0); p0.grad=g;p1.grad=g.clone()
    times={}
    for k in ((0,1) if r%2 else (1,0)):
        t=perf_counter(); c=process_time()
        try:steps[k](opts[k],0.01,0.004,boundary)
        except EndOfGroup:pass
        else:raise AssertionError('head boundary missing')
        times[k]=(perf_counter()-t,process_time()-c)
        if r:wall[k].append(times[k][0]);cpu[k].append(times[k][1])
    for ps in (zip(opts[0].muon,opts[1].muon),zip(opts[0].buf,opts[1].buf)):
        assert all(torch.equal(x,y) for x,y in ps)
    print('round',r,'wall/process seconds reference and candidate',times[0],times[1],flush=True)
print('wall_medians',*[median(v) for v in wall],'median_paired_speedup',median(x/y for x,y in zip(*wall)),'process_medians',*[median(v) for v in cpu],flush=True)
