"""Run outside both recipes. Inputs: baseline recipe, candidate recipe, train-only checkpoint and fixture root."""
import gzip
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity
sys.path.append('/task')
from nanotb.bpb import token_bits, causal_check, stateless_probe_init, stateless_probe_check
from nanotb.score import load_model

base, candidate, ckpt, fixture = map(Path, sys.argv[1:])
old = (base/'model.py').read_bytes()
needle = b'out[i:i + 4096] = (h[i:i + 4096] @ W.t()).float()'
assert old.count(needle) == 1 and old.replace(needle,b'out[i:i + 4096].copy_(h[i:i + 4096] @ W.t())') == (candidate/'model.py').read_bytes()
for p in base.glob('*.py'):
    if p.name != 'model.py': assert p.read_bytes() == (candidate/p.name).read_bytes()
torch.set_num_threads(1)
a,b = [load_model(str(d),str(ckpt),'cpu') for d in (base,candidate)]
with gzip.open(fixture/'train/sessions.jsonl.gz','rt') as f:
    ids = [a.tokenize(json.loads(next(f))['text'])[:769] for _ in range(4)]
assert min(map(len,ids)) >= 513
seq = torch.tensor(list(itertools.chain.from_iterable(x+[a.eos_id] for x in ids)))
seq = seq.repeat(4)
res={}
for mode in ('0','1'):
    os.environ['NANOTB_CPU_BF16_TEST']=mode
    for batch,n in ((1,1),(1,512),(9,455),(8,512),(17,241)):
        inp=seq[:batch*n].reshape(batch,n); ref=a.logits(inp); got=b.logits(inp)
        assert ref.shape==got.shape==(batch,n,a.model.c['vocab']) and ref.dtype==got.dtype==torch.float32
        assert torch.isfinite(got).all() and torch.equal(ref,got);del ref,got
    def score(m):return [token_bits(m,x,'cpu',max_window=512) for x in ids]
    truth=score(a)
    for x,y in zip(truth,score(b)):np.testing.assert_array_equal(x,y)
    probe=stateless_probe_init(b,ids[0],'cpu',max_window=128)
    b.logits(torch.tensor(ids[-1][-17:])[None])
    assert stateless_probe_check(b,probe,'cpu')['ok'] and causal_check(b,ids[1],'cpu',max_window=128)['ok']
    allocations=[]
    for m in (a,b):
        with profile(activities=[ProfilerActivity.CPU],profile_memory=True,record_shapes=True) as prof:
            m.logits(seq[:4096].reshape(8,512))
        # Filter the conversion of the full head tile, not model parameters/hidden activations.
        allocations.append(sum(e.cpu_memory_usage for e in prof.events() if e.name=='aten::_to_copy' and e.input_shapes[0]==[4096,m.model.c['vocab']]))
    assert allocations==([0,0] if mode=='0' else [4096*a.model.c['vocab']*4,0]), allocations
    clocks=np.zeros((6,3)); models=(a,a,b)
    for i,order in enumerate(itertools.permutations(range(3))):
        for j in order:
            t=time.perf_counter(); actual=score(models[j]);clocks[i,j]=time.perf_counter()-t
            for x,y in zip(truth,actual):np.testing.assert_array_equal(x,y)
    res[mode]=dict(token_counts=list(map(len,ids)),conversion_alloc_bytes=allocations,warm_set_seconds=clocks.tolist(),B_over_A=clocks[:,2].sum()/clocks[:,0].sum(),A2_over_A=clocks[:,1].sum()/clocks[:,0].sum(),wins=int((clocks[:,2]<clocks[:,:2].min(1)).sum()))
    print(json.dumps({mode:res[mode]}),flush=True)
