"""Test original vs patched StageLoader planning methods, not the ring producer."""
import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import heapq
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from epoch_plans import EpochPlans


def fixture(path):
    tree=ast.parse(path.read_text()); tree.body=[f for f in tree.body if getattr(f,'name','') in {'build_eval_aligned_bins','compute_bin_costs','pack_epoch_sharded_bins','build_serpentine_workmatched_perm','StageLoader'}]
    for f in tree.body:
        if isinstance(f,ast.ClassDef): f.body=[m for m in f.body if getattr(m,'name','') in {'cursor_state','_load_epoch'}]
    env=dict(np=np,heapq=heapq,GoldenEpochResampler=object,EpochPlans=EpochPlans);exec(compile(tree,str(path),'exec'),env);return env


def deep_bytes(obj,seen):
    if id(obj) in seen:return 0
    seen.add(id(obj));n=sys.getsizeof(obj)
    if isinstance(obj,dict):return n+sum(deep_bytes(k,seen)+deep_bytes(v,seen) for k,v in obj.items())
    if isinstance(obj,(tuple,list)):return n+sum(deep_bytes(v,seen) for v in obj)
    if isinstance(obj,np.ndarray):assert obj.flags.owndata
    return n


def run(refs,data,seed):
    rng=np.random.default_rng(seed); offs=np.load(data/'offsets.npy'); ix=rng.choice(len(offs),min(8192,len(offs)),replace=False);offs=offs[ix]
    toks=np.memmap(data/'tokens.bin',np.uint32,'r'); hashes=rng.bit_generator.random_raw(len(offs)); shards=rng.integers(0,16,len(offs)); counters=[Counter(),Counter()]
    def make(k):
        def pack(t,e):
            counters[k][t,e]+=1
            return refs[k]['pack_epoch_sharded_bins'](offs,t,shards,16,None,hashes,True,128,e,[-1,1024]*6)
        return pack
    packers=[make(0),make(1)]; caches=[{},EpochPlans(packers[1])];ld=[env['StageLoader']() for env in refs]
    for k,l in enumerate(ld):
        l.epoch_cache=caches[k];l.pack_fn=packers[k];l.bl=2;l.B=16;l.data_seed=seed;l.work_match_block=128
    torch.manual_seed(seed); net=torch.nn.Sequential(torch.nn.Embedding(128,16),torch.nn.Linear(16,128));nets=[net,copy.deepcopy(net)];opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in nets];losses=[];walls=[]; cursor_checks=0
    for t in [16384,32768]:
        for l in ld:l.T=t;l._cur_ep=-1;l._init_ep=0;l._init_ep_step=1
        cumulative=0
        for e in range(8):
            wall=[None,None]
            for k in ((0,1) if (seed+e)%2 else (1,0)):
                start=perf_counter();ld[k]._load_epoch(e);wall[k]=perf_counter()-start
            walls.append(wall);a,b=ld
            assert a.bins==b.bins and a.shard_bounds==b.shard_bounds and a.bin_costs.tobytes()==b.bin_costs.tobytes() and a._perm.tobytes()==b._perm.tobytes()
            cumulative+=a.n_ep_steps
            for step in rng.integers(0,cumulative-1,12):
                assert a.cursor_state(step)==b.cursor_state(step);cursor_checks+=1
            pairs=[]
            for k,l in enumerate(ld):
                rows=[]
                for bi in l._perm[:4]:
                    _,s,h,_=l.bins[bi][0];length=min(33,h-s);x=np.zeros(33,np.int64);x[:length]=toks[s:s+length]%128;rows.append(x)
                x=torch.from_numpy(np.stack(rows));opt=opts[k];opt.zero_grad();loss=torch.nn.functional.cross_entropy(nets[k](x[:,:-1]).flatten(0,1),x[:,1:].flatten());loss.backward();opt.step();pairs.append(loss.item())
            assert pairs[0]==pairs[1] and all(torch.equal(p,q) for p,q in zip(nets[0].parameters(),nets[1].parameters()));losses.append(pairs[0])
    st=caches[1]; before=counters[1].copy();assert all(st.count(*key)==len(v[0]) for key,v in caches[0].items()) and before==counters[1]
    retained=[deep_bytes(caches[0],set()),deep_bytes((st.recent,st.counts),set())];assert len(st.recent)==2 and len(st.counts)==16 and len(caches[0])==16 and counters[0]==counters[1]
    # Exercise a real cursor transition onto unseen epoch 8, not just same-epoch fractions.
    n=sum((len(caches[0][32768,e][0])+15)//16 for e in range(8))-1
    assert ld[0].cursor_state(n)==ld[1].cursor_state(n)==(8,0.)
    for l in ld:l.T=16384;l._cur_ep=-1;l._load_epoch(0)
    assert ld[0].bins==ld[1].bins and ld[0]._perm.tobytes()==ld[1]._perm.tobytes() and counters[1][16384,0]==2
    # Concurrent producer and cursor queries on one shared cache, independent read-only inputs.
    def producer():
        for ep in range(8):
            bins,_,cost=st.plan(16384,ep); rb,_,rc=caches[0][16384,ep];assert bins==rb and cost.tobytes()==rc.tobytes()
    def cursor():
        for ep in list(range(8))*64:assert st.count(16384,ep)==len(caches[0][16384,ep][0])
    with ThreadPoolExecutor(2) as pool:
        tasks=[pool.submit(f) for f in (producer,cursor)]
        for task in tasks:task.result()
    return dict(seed=seed,retained_bytes=retained,full_plans=[16,2],cursor_checks=cursor_checks+1,seconds=walls,median_paired=median(a/b for a,b in walls),losses=losses)


if __name__=='__main__':
    p,q=map(Path,sys.argv[1:3]);assert hashlib.sha256(p.read_bytes()).hexdigest()=='9701b3d2ca23ad62680944f0cb2826ec341e79898b6c49b05b71c998510482a4';refs=[fixture(p),fixture(q)];assert 'count' in refs[1]['StageLoader'].cursor_state.__code__.co_names and 'count' not in refs[0]['StageLoader'].cursor_state.__code__.co_names
    torch.set_num_threads(1);print(json.dumps([run(refs,Path(sys.argv[3]),seed) for seed in (56,57)],indent=2))
