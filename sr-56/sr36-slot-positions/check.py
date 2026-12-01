"""Run outside exported trees. Extract only pinned loader and metadata functions."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import queue
from statistics import median
import sys
import threading
from time import perf_counter
from types import SimpleNamespace
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from slot_positions import slot_positions


def extract(path,names,env):
    tree=ast.parse(path.read_text()); tree.body=[v for v in tree.body if getattr(v,'name',None) in names];assert len(tree.body)==len(names)
    exec(compile(tree,str(path),'exec'),env);return SimpleNamespace(**{k:env[k] for k in names})


def run(ref,alt,meta,seed):
    rng=np.random.default_rng(seed); tok=rng.integers(0,128,400000,dtype=np.uint16);cat=rng.integers(0,9,len(tok),dtype=np.uint8)
    def random_segs(t,i):
        segs=[]; rem=t if i%3 else int(rng.integers(t+1))
        while rem:
            n=rem if i%2 else int(rng.integers(1,rem+1));lo=int(rng.integers(len(tok)-n));sf=int(rng.choice([0,0,1,n,n+1,max(0,n//5)]));segs.append((int(rng.choice([-1,0,5])),lo,lo+n,sf));rem-=n
        return segs
    for i in range(128):
        b=int(rng.integers(0,5)); t=int(rng.choice([0,1,2,127,2048,2049])); ids=np.where(rng.random((b,t)) < [0.,1.,.5,.001][i%4],2,3)
        cu,mx,pos,dk=meta(ids,2); dst=np.full(ids.size+1,-77,np.int32); out=~pos; keep=~dk
        k,m=slot_positions(ids,2,dst,out,keep); assert m==mx and np.array_equal(cu,dst[:k]) and np.array_equal(out,pos) and np.array_equal(keep,dk)
    result=[]
    for t,b in [(16384,16),(32768,8)]:
        bins=[random_segs(t,i) for i in range(3*b+1)];costs=np.array([sum(j[2]-j[1] for j in seg)/t for seg in bins]);helper=[];threaded=[]
        ids=tok[:(b//8)*t].reshape(-1,t).astype(np.int64); c=np.empty(ids.size+1,np.int32); p=np.empty(ids.size,np.int64); keep=np.empty(ids.size,bool)
        for i in range(8):
            pair=[None,None]
            for k in ((0,1) if (seed+i)%2 else (1,0)):
                start=perf_counter()
                for j in range(96):
                    if k:slot_positions(ids,2,c,p,keep)
                    else:
                        cu,mx,pos,dk=meta(ids,2); c[:len(cu)]=cu; p[:]=pos; keep[:]=dk
                pair[k]=perf_counter()-start
            helper.append(pair)
        def loader(k):
            return (ref,alt)[k].StageLoader(tok,cat,t,b,seed%8,8,seed,1,2,32,{},lambda T,ep:(bins,[0,len(bins)],costs))
        loaders=[loader(k) for k in range(2)];torch.manual_seed(seed);base=torch.nn.Sequential(torch.nn.Embedding(128,16),torch.nn.Linear(16,128));nets=[base,copy.deepcopy(base)];opts=[torch.optim.AdamW(m.parameters(),lr=.001) for m in nets];losses=[];cpu=torch.device('cpu')
        try:
            for i in range(48):
                batches=[l.next(cpu) for l in loaders];assert len(batches[0])==8 and all(torch.equal(a,b) if torch.is_tensor(a) else a==b for a,b in zip(*batches))
                if i<8:
                    pair=[]
                    for m,opt,(ids,cu,mx,pos,dk,tgt,cats,valid) in zip(nets,opts,batches):
                        sel=slice(None,None,32);opt.zero_grad(); weights=valid[sel]*(1.+cats[sel].float()/10+dk[sel].float()/20); ce=torch.nn.functional.cross_entropy(m((ids[sel]+pos[sel])%128),tgt[sel],reduction='none');loss=(ce*weights).sum()/weights.sum().clamp_min(1.);loss.backward();opt.step();pair.append(loss.item())
                    assert pair[0]==pair[1] and all(torch.equal(a,b) for a,b in zip(nets[0].parameters(),nets[1].parameters()));losses.append(pair[0])
        finally:
            for l in loaders:l.stop()
        for i in range(6):
            pair=[None,None]
            for k in ((0,1) if (seed+i)%2 else (1,0)):
                l=loader(k)
                try:
                    for _ in range(8):l.next(cpu)
                    start=perf_counter()
                    for _ in range(96):l.next(cpu)
                    pair[k]=perf_counter()-start
                finally:l.stop()
            threaded.append(pair)
        result.append(dict(t=t,b=b,losses=losses,helper_seconds=helper,threaded_seconds=threaded,helper_ratio=median(a/b for a,b in helper),threaded_ratio=median(a/b for a,b in threaded)))
    return result


if __name__=='__main__':
    p,q,m=map(Path,sys.argv[1:]); assert hashlib.sha256(p.read_bytes()).hexdigest()=='794b0c136a0a7ab40629486941484ea219c51393095a5058b5827060ab7a7b76'; assert hashlib.sha256(m.read_bytes()).hexdigest()=='d15f8d01ef6f2f54dfd97efe88ac224e3f82f4cb75b92f7cad2b4ca6e8fe8a77'
    assert hashlib.sha256(q.read_bytes()).hexdigest()=='1158a24a0427e1ee1e813255926263bbbc5c6e51acacadc151a65acc8a8bee3f'
    M=extract(m,{'doc_boundaries_and_pos_np'},dict(np=np,EOS_ID=2));names={'StageLoader','build_serpentine_workmatched_perm','_pad_tail_2048','assemble_and_tag_bin_fast','build_dense_targets'}
    refs=[extract(src,names,dict(M=M,np=np,torch=torch,queue=queue,threading=threading,slot_positions=slot_positions)) for src in (p,q)]
    assert 'slot_positions' not in refs[0].StageLoader._run.__code__.co_names and 'slot_positions' in refs[1].StageLoader._run.__code__.co_names
    torch.set_num_threads(1);print(json.dumps({s:run(*refs,M.doc_boundaries_and_pos_np,s) for s in (56,57)},indent=2))
