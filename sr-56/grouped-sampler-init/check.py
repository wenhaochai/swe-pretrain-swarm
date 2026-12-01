"""Run outside the pinned export; only the source-offset array is read from train."""
import ast, collections, hashlib, heapq, json, sys
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from grouped_sampler import grouped_sampler


def same(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()


def states(a,b):
    assert a.N==b.N
    for k in ('always_idx','rest_idx','rest_c_prev','rest_c_curr','rest_u0'): same(getattr(a,k),getattr(b,k))
    for ep in (-1,0,1,2,3,17,103,4001): same(a.sample_mask(ep),b.sample_mask(ep))


def setup(p,repo,hold,seed,k):return classes[k](p,repo,hold,seed)


def replay(out,seed):
    # Next-token task on deterministic synthetic rows keyed by selected source offsets.
    bins,bounds,costs,order=out; torch.manual_seed(seed)
    net=torch.nn.Sequential(torch.nn.Embedding(128,16),torch.nn.Linear(16,128)); opt=torch.optim.AdamW(net.parameters(),lr=.002); losses=[]
    for i in range(8):
        rows=[torch.arange(lo, min(lo+64,hi))%128 for _,lo,hi,_ in bins[order[i]]]; ids=torch.cat(rows)
        assert len(ids)>1; opt.zero_grad(); loss=torch.nn.functional.cross_entropy(net(ids[:-1]),ids[1:]); loss.backward(); opt.step();losses.append(loss.item())
    return losses,hashlib.sha256(b''.join(x.detach().numpy().tobytes() for x in net.parameters())).hexdigest()


if __name__=='__main__':
    train,offsets=map(Path,sys.argv[1:]); assert hashlib.sha256(train.read_bytes()).hexdigest()=='9701b3d2ca23ad62680944f0cb2826ec341e79898b6c49b05b71c998510482a4'
    names={'GoldenEpochResampler','pack_epoch_sharded_bins','build_eval_aligned_bins','compute_bin_costs','build_serpentine_workmatched_perm'};tree=ast.parse(train.read_text());tree.body=[x for x in tree.body if getattr(x,'name',None) in names];assert len(tree.body)==len(names)
    env=dict(np=np,collections=collections,heapq=heapq);exec(compile(tree,str(train),'exec'),env);parent=env['GoldenEpochResampler'];classes=(parent,grouped_sampler(parent));assert classes[1].sample_mask is parent.sample_mask
    torch.set_num_threads(1);rng=np.random.default_rng(561);probs=[-1,0,.001,.05,.3,.999,1,np.nan]
    for case in range(512):
        n=case%97;r=rng.integers(-2,1+case%41,n);p=rng.choice(probs,n).astype(np.float32 if case%2 else np.float64);h=set(range(0,n,case%7+1))|{-1,n};states(*(setup(p,r,h,case,k) for k in range(2)))
    off=np.load(offsets,allow_pickle=False); rng=np.random.default_rng(56); n=len(off); sh=rng.integers(0,8,n); hashes=rng.integers(0,2**63,n,dtype=np.uint64); hold=set(range(1,n,83));cells=[]
    for seed,g in ((56,64),(57,max(1,int(n**.75)))):
        rng=np.random.default_rng(seed);r=rng.integers(0,g,n);p=rng.choice(probs[:-1],n).astype(np.float32)
        def make(k):return setup(p,r,hold,seed,k)
        def pack(s,ep):
            bins,bounds,costs=env['pack_epoch_sharded_bins'](off,16384,sh,8,s,hashes,True,128,ep,[2048,-1]*6)
            perm=env['build_serpentine_workmatched_perm'](bounds,costs,16,2,64,seed,ep);return bins,bounds,costs,perm
        states(make(0),make(1));losses=[]
        for ep in (0,1,13):
            a,b=(pack(make(k),ep) for k in range(2));assert a[:2]==b[:2];same(a[2],b[2]);same(a[3],b[3]);v=replay(a,seed);assert v==replay(b,seed);losses.append(v)
        pairs=[]
        for phase in ('init+8masks','init+first-pack+perm'):
            raw=[]
            for i in range(8):
                pair=[None,None]
                for k in ((0,1) if i%2==0 else (1,0)):
                    start=perf_counter();s=make(k)
                    if phase=='init+8masks':
                        for ep in range(8):s.sample_mask(ep)
                    else:pack(s,i)
                    pair[k]=perf_counter()-start
                raw.append(pair)
            pairs.append(dict(phase=phase,raw=raw,ratio=median(a/b for a,b in raw),saved_ms=median((a-b)*1000 for a,b in raw),wins=sum(a>b for a,b in raw)))
        cells.append(dict(seed=seed,groups=g,losses_and_hash=losses,measures=pairs))
    print(json.dumps(dict(n=n,edge_cases=512,cells=cells),indent=2))
