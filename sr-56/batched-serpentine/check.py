"""CPU-only. Supply the pinned sr-26 trainer, train offsets and train tokens."""
import ast, hashlib, heapq, json, sys
from pathlib import Path
from statistics import median
from time import perf_counter
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from batched_serpentine import batched_serpentine


def replay(perm,bins,seed,rank):
    torch.manual_seed(seed); net=torch.nn.Sequential(torch.nn.Embedding(256,12),torch.nn.Linear(12,256));opt=torch.optim.AdamW(net.parameters()); losses=[]
    for batch in perm.reshape(-1,16)[:8]:
        seq=[]
        for i in batch[2*rank:2*rank+2]:
            _,lo,hi,_=bins[i][0];seq.append(torch.tensor(src[lo:min(hi,lo+128)].astype(np.int64)%256))
        x=torch.cat([s[:-1] for s in seq]);y=torch.cat([s[1:] for s in seq]);opt.zero_grad();loss=torch.nn.functional.cross_entropy(net(x),y);loss.backward();opt.step();losses.append(loss.item())
    return losses,hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()


if __name__=='__main__':
    train,of,tok=map(Path,sys.argv[1:]);assert hashlib.sha256(train.read_bytes()).hexdigest()=='9701b3d2ca23ad62680944f0cb2826ec341e79898b6c49b05b71c998510482a4'; t=ast.parse(train.read_text());names={'build_serpentine_workmatched_perm','pack_epoch_sharded_bins','build_eval_aligned_bins','compute_bin_costs'};t.body=[a for a in t.body if getattr(a,'name',None) in names];assert len(t.body)==4
    env=dict(np=np,heapq=heapq,GoldenEpochResampler=object);exec(compile(t,str(train),'exec'),env);orig=env['build_serpentine_workmatched_perm'];alt=batched_serpentine(orig);rng=np.random.default_rng(5656)
    checked=0
    for i in range(512):
        B=int(rng.choice([1,2,4,8,16,32,64]));bl=int(rng.choice([1,2,4,8,16]));n=int(rng.choice([0,1,B-1,B,2*B-1,2*B,int(rng.integers(2,6000))]));bounds=np.r_[0,np.sort(rng.integers(0,n+1,6)),n].tolist();cost=rng.choice([0.,1.,1e-12,1e12],size=n) if i%2 else rng.random(n);args=(bounds,cost,B,bl,int(rng.integers(1,160)),i,i%7)
        # Production rank-local batch never exceeds and divides global batch.
        if B%bl:continue
        assert np.array_equal(orig(*args),alt(*args));checked+=1
    torch.set_num_threads(1);off=np.load(of,allow_pickle=False);src=np.memmap(tok,np.uint32,'r');cells=[]
    for seed,T in [(56,16384),(57,32768)]:
        rng=np.random.default_rng(seed);sh=rng.integers(0,16,len(off));hashes=rng.integers(0,2**63,len(off),dtype=np.uint64)
        def pack(ep):return env['pack_epoch_sharded_bins'](off,T,sh,16,None,hashes,True,128,ep,[2048,-1]*6)
        bins,bounds,cost=pack(1); common=(16,2,64,seed,1);p,q=(f(bounds,cost,*common) for f in (orig,alt));assert p.dtype==q.dtype and p.tobytes()==q.tobytes();replays=[]
        for rank in (0,7):
            a=replay(p,bins,seed,rank);assert a==replay(q,bins,seed,rank);replays.append(a)
        measures=[]
        for full in (False,True):
            pairs=[]
            for rep in range(8):
                times=[None,None]; outputs=[None,None]
                for k in ((0,1) if rep%2==0 else (1,0)):
                    start=perf_counter()
                    if full: b,h,c=pack(rep)
                    else: h,c=bounds,cost
                    outputs[k]=(orig,alt)[k](h,c,16,2,64,seed,rep); times[k]=perf_counter()-start
                    if full: del b,h,c
                assert np.array_equal(*outputs); pairs.append(times)
            measures.append(dict(full=full,raw=pairs,ratio=median(a/b for a,b in pairs),saved_ms=median((a-b)*1000 for a,b in pairs),wins=sum(a>b for a,b in pairs)))
        cells.append(dict(seed=seed,T=T,bins=len(bins),replays=replays,measures=measures))
    print(json.dumps(dict(edge_checks=checked,cells=cells),indent=2))
