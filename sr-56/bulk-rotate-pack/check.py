"""Extract only pinned schedule functions; no parent model or training side effects."""
import ast
import hashlib
import heapq
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bulk_rotate import bulk_rotating


def fixture(path):
    data=path.read_bytes(); assert hashlib.sha256(data).hexdigest()=='9701b3d2ca23ad62680944f0cb2826ec341e79898b6c49b05b71c998510482a4'
    names={'build_eval_aligned_bins','compute_bin_costs','pack_epoch_sharded_bins','build_serpentine_workmatched_perm'}
    tree=ast.parse(data); tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names]; assert len(tree.body)==4
    env=dict(np=np,heapq=heapq,GoldenEpochResampler=object); exec(compile(tree,str(path),'exec'),env)
    return env


def edges(stock,alt,rng):
    for i in range(512):
        t=int(rng.choice([1,3,7,16,65,1024])); n=int(rng.integers(0,64)); lens=rng.choice([0,1,t-1,t,t+1,2*t-1,3*t+3],n)
        end=lens.cumsum()+2**33; off=np.stack([end-lens,end],axis=1); ids=rng.integers(0,n,size=n) if n else []
        hs=rng.bit_generator.random_raw(n) if i%3 else None
        args=(bool(i%5),hs,[-8,1,t,8192][i%4],[-1,0,1,5,2**80][i%5])
        for fn_idx in (lambda:None,lambda:iter(ids)):
            assert stock(off,t,fn_idx(),*args)==alt(off,t,fn_idx(),*args)


def replay(seed,packs,tokens):
    torch.manual_seed(seed); model=torch.nn.Sequential(torch.nn.Embedding(256,24),torch.nn.Linear(24,256))
    import copy
    nets=[model,copy.deepcopy(model)]; opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in nets]; losses=[]
    for j in range(8):
        pair=[]
        for (bins,_,_,perm),m,opt in zip(packs,nets,opts):
            rows=[]
            for ix in perm[j*4:j*4+4]:
                _,a,b,_=bins[ix][0]; row=np.zeros(33,np.int64); length=min(b-a,33); row[:length]=tokens[a:a+length]%256; rows.append(row)
            batch=torch.from_numpy(np.stack(rows)); opt.zero_grad(); loss=F.cross_entropy(m(batch[:,:-1]).reshape(-1,256),batch[:,1:].flatten());loss.backward();opt.step();pair.append(loss.item())
        assert pair[0]==pair[1] and all(torch.equal(a,b) for a,b in zip(nets[0].parameters(),nets[1].parameters()));losses.append(pair[0])
    return losses


def run(path,data,seed):
    refs=[fixture(path),fixture(path)]; orig=refs[0]['build_eval_aligned_bins']; alt=bulk_rotating(orig); refs[1]['build_eval_aligned_bins']=alt
    rng=np.random.default_rng(seed);edges(orig,alt,rng)
    offs=np.load(data/'offsets.npy'); toks=np.memmap(data/'tokens.bin',np.uint32,'r'); n=len(offs)
    hashes=rng.bit_generator.random_raw(n); shards=rng.integers(0,16,n,dtype=np.int32)
    windows=[-1,1024,1024]*4; result={}
    for t in (16384,32768):
        ht=[];st=[]; loss=None
        for ep in range(7):
            helper=[None,None]; schedule=[None,None]; packs=[None,None]; hb=[None,None]
            for k in ((0,1) if (ep+seed)%2==0 else (1,0)):
                env=refs[k]; begin=perf_counter(); hb[k]=env['build_eval_aligned_bins'](offs,t,None,True,hashes,8192,ep); helper[k]=perf_counter()-begin
                begin=perf_counter();bins,bounds,cost=env['pack_epoch_sharded_bins'](offs,t,shards,16,None,hashes,True,8192,ep,windows)
                p=env['build_serpentine_workmatched_perm'](bounds,cost,16,2,128,seed,ep); schedule[k]=perf_counter()-begin; packs[k]=bins,bounds,cost,p
            assert hb[0]==hb[1] and packs[0][:2]==packs[1][:2]
            for a,b in zip(packs[0][2:],packs[1][2:]):assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
            if ep==0:loss=replay(seed,packs,toks)
            else:ht.append(helper);st.append(schedule)
            del hb,packs,bins,bounds,cost,p
        result[t]=dict(helper_seconds=ht,schedule_seconds=st,helper_ratio=median(a/b for a,b in ht),schedule_ratio=median(a/b for a,b in st),replay_losses=loss)
    return result


if __name__=='__main__':
    torch.set_num_threads(1);print(json.dumps({s:run(Path(sys.argv[1]),Path(sys.argv[2]),s) for s in (56,57)},indent=2))
