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
for path, digest in [(owner/'train.py', 'cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'), (owner/'model.py', 'e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'), (patched, '4b37ac9c3b21e9ebf110b5b967c1a743412be56e3735ad4be1b373fafb04f32b')]:
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
sys.path.insert(0, str(owner.resolve()))
import train
sys.path.insert(0,str(Path(__file__).resolve().parent))
assert hashlib.sha256(Path(__file__).with_name("scratch_ce.py").read_bytes()).hexdigest()=="b23d1f684175a67e4db516a56488e87d56de4e076addbe216bce3c3e8ab1c999"
spec = importlib.util.spec_from_file_location('fixed_train', patched)
fixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixed)
assert fixed._ce_chunk.__module__ == "scratch_ce" and train._ce_chunk is not fixed._ce_chunk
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

def pair(i, fn):
    times, values = [None]*2, [None]*2
    for k in [(seed+i)%2, (seed+i+1)%2]:
        t = perf_counter(); values[k] = fn(k); times[k] = perf_counter()-t
    equal(*values)
    return times

def ce(k, h, weight, tgt, mask, inv, buf):
    if k:
        return fixed.ChunkedCE.apply(h, weight, tgt, mask, 17, buf)
    return train.ChunkedCE.apply(h, weight, tgt, mask, 17, buf)

# Fixed mask for each fixture, including no valid targets. Nonmultiple chunk tails.
head = []
for n, vocab in [(1,256), (33,256), (257,4096)]:
    w = torch.randn(vocab, 64); h = torch.randn(n, 64).bfloat16(); y = torch.randint(vocab, (n,)); y[::3] = 0
    mask = torch.linspace(0.25,1.5,n); mask[::32] = 0; inv = 1./mask.sum().clamp(min=1.)
    arm_h = [h.clone().requires_grad_() for _ in range(2)]; bufs = [torch.empty_like(w) for _ in range(2)]
    def run(k):
        x = arm_h[k]; x.grad = None
        loss = ce(k, x, w, y, mask, inv, bufs[k]); loss.backward(); return loss.detach(), x.grad, bufs[k]
    rows = [pair(i, run) for i in range(10)][2:]; head.append(dict(n=n,vocab=vocab, pairs=rows, ratio=median(a/b for a,b in rows)))

cfg = dict(M.CONFIG, vocab=256, hidden=64, inter=96, layers=6, heads=4, kv_heads=2, head_dim=16, d_rel=8, rel_extent=32, loop_start=2, loop_end=4, n_layers_per_attn_res_block=2, checkpoint_loop=True)
nets = [M.Inkling2Mini(cfg) for _ in range(2)]; nets[0].init_weights(seed); nets[1].load_state_dict(nets[0].state_dict())
opts = [train.MuonH(net) for net in nets]; bufs = [torch.empty_like(net.lm_head.weight) for net in nets]
rng = np.random.default_rng(seed); tok = np.memmap('/data/train/tokens.bin', dtype=np.uint32, mode='r'); offsets = np.load('/data/train/offsets.npy')
cu = torch.tensor([0,32,64], dtype=torch.int32); mask = torch.ones(2,32); mask[:,-1] = 0; mask = mask.flatten(); inv = 1./mask.sum().clamp(min=1.)
steps = []
for i in range(8):
    docs = []
    while len(docs) < 2:
        lo,hi = offsets[rng.integers(len(offsets))]
        if hi-lo < 32: continue
        s = rng.integers(lo,hi-31); docs.append(tok[s:s+32]%256)
    ids = torch.from_numpy(np.concatenate(docs).astype(np.int64)); y = torch.roll(ids,-1)
    def run(k):
        net = nets[k]; net.zero_grad(set_to_none=True); h = net.hidden(ids,cu,32,num_passes=2+i%2)
        loss = ce(k,h,net.lm_head.weight,y,mask,inv,bufs[k]); loss.backward(); net.lm_head.weight.grad = bufs[k]; opts[k].step(.01,.004)
        return loss.detach()
    steps.append(pair(i, run))
    equal(nets[0].state_dict(),nets[1].state_dict()); equal(opts[0].state_dict(),opts[1].state_dict()); equal([p.grad for p in nets[0].parameters()],[p.grad for p in nets[1].parameters()])
# Separate one-call single-chunk profile; no profiler within the update timings.
from torch.profiler import profile, ProfilerActivity
n,vocab=257,4096
with torch.no_grad():
    h=torch.randn(n,64,dtype=torch.bfloat16);w=torch.randn(vocab,64,dtype=torch.bfloat16)
    tgt=torch.randint(vocab,(n,));mask=torch.rand(n);inv=1./mask.sum();out=torch.empty(n,vocab,dtype=torch.bfloat16)
    alloc=[];outcomes=[]
    for f in (train._ce_chunk,fixed._ce_chunk):
        f(h,w,tgt,mask,inv,out)
        with profile(activities=[ProfilerActivity.CPU],profile_memory=True) as prof:
            loss=f(h,w,tgt,mask,inv,out)
        outcomes.append((loss.clone(),out.clone()))
        alloc.append(sum(max(0,e.self_cpu_memory_usage) for e in prof.events()))
    equal(*outcomes)
print(json.dumps(dict(seed=seed,head=head,step_pairs=steps,step_ratio=median(a/b for a,b in steps),positive_self_cpu_bytes=alloc)))
