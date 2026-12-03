"""Stage-one coverage from TRAIN metadata and source-offset proxies, not scored losses."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v1-sibling-strata'))
from audit import candidate, defaultdict, json, np, r


def compare(off,meta,seed):
    n=len(off); lens=off[:,1]-off[:,0]; rng=np.random.default_rng(seed+5208)
    ph=rng.integers(2**62,size=n); hv=rng.integers(2**62,size=n); shards=rng.integers(16,size=n)
    hold=set(r.pick_unseen_holdout_docs(off,meta,ph,160,seed,32768,prefer_res1=True)); assert hold
    rv,repos,inst,*_=meta; by=defaultdict(list)
    for i in range(n):
        if i not in hold: by[inst[i] or f'__h_{int(ph[i])}'].append(i)
    med=int(np.median([lens[i] for i in range(n) if i not in hold])); primary={max(g,key=lambda i:(rv[i]==1,-abs(int(lens[i])-med),-i)) for g in by.values()}
    rows={}
    for name,impl in [('stock',r),('candidate',candidate)]:
        p,rid,st=impl.compute_selection_plan(off,meta,ph,hold,32768,True,.75,.5,.16,.22); assert all(st[k] for k in ('use_inst','use_repo','use_res'))
        rs=r.GoldenEpochResampler(p,rid,hold,seed+777,force_one_per_repo=True)
        bins,bounds,cost=r.pack_epoch_sharded_bins(off,16384,shards,16,rs,hv,True,4096,0,layer_windows=[-1 if i%6==3 else 1024 for i in range(18)])
        perm=r.build_serpentine_workmatched_perm(bounds,cost,16,2,64,seed+1000,0); assert len(perm)>=128*16
        for steps in (64,128):
            spans=[(i,hi-lo) for j in perm[:16*steps] for i,lo,hi,_ in bins[j]]; ids={i for i,_ in spans}; assert not ids&hold
            rows[name,steps]=dict(tokens=sum(k for _,k in spans),sibling_tokens=sum(k for i,k in spans if i not in primary),tasks=len({(repos[i],inst[i] or f'__h_{int(ph[i])}') for i in ids}),repos=len({repos[i] for i in ids if repos[i]}),missing_task=sum(not inst[i] for i in ids),missing_repo=sum(not repos[i] for i in ids))
    for steps in (64,128):
        a,b=rows['stock',steps],rows['candidate',steps]; d=b['sibling_tokens']/b['tokens']-a['sibling_tokens']/a['tokens']; tr=b['tasks']/a['tasks']; rr=b['repos']/a['repos'];print(json.dumps(dict(seed=seed,steps=steps,stock=a,candidate=b,sibling_lift=d,task_ratio=tr,repo_ratio=rr,passed=d>=.02 and min(tr,rr)>=.97)),flush=True)


if __name__=='__main__':
    off=np.load('/data/train/offsets.npy',allow_pickle=False); meta,_,err=r.AsyncMetadataScanner('/data/train',len(off),timeout_s=900).join(); assert meta is not None,err
    for seed in (0,57,149):compare(off,meta,seed)
