"""Measure data-plan changes, never model quality; keep only aggregate statistics."""
from collections import defaultdict
import importlib.util
import json
from pathlib import Path
import numpy as np

ref=Path(__file__).resolve().parents[1]/'data-v1-control15/recipe/train.py'
spec=importlib.util.spec_from_file_location('pinned_reference',ref)
r=importlib.util.module_from_spec(spec); spec.loader.exec_module(r)


candidate_spec=importlib.util.spec_from_file_location('stratified_reference',Path(__file__).parent/'recipe/train.py')
candidate=importlib.util.module_from_spec(candidate_spec); candidate_spec.loader.exec_module(candidate)


def fixture():
    n=48; end=np.cumsum(np.arange(n)+60); off=np.column_stack((np.r_[0,end[:-1]],end)); ph=np.arange(n)//2; hold={3,4}; rv=np.resize([-1,0,1,1,0,1],n); names=[str(i//3) for i in range(n)]; repos=[str(i%5) for i in range(n)]
    for meta,frac,identical in [(None,.75,True),((rv,repos,['']*n),.75,True),((rv*0,repos,names),.75,True),((rv,repos,names),1.,True),((rv,repos,names),.75,True),((rv,repos,names),.30,False)]:
        p,q=[impl.compute_selection_plan(off,meta,ph,hold,128,True,frac,.5,.16,.22)[0] for impl in (r,candidate)]
        assert not q[list(hold)].any() and np.isfinite(q).all() and (q>=0).all() and (q<=1).all()
        if identical: assert np.array_equal(q,p)
        else:
            assert not np.array_equal(q,p)
            for label in np.unique(rv):
                g=rv==label; w=np.minimum(128,np.diff(off).ravel())[g]; assert np.isclose(w@q[g],w@p[g],rtol=1e-6)


def audit(off,meta,seed):
    n=len(off); T=32768; lens=off[:,1]-off[:,0]; eff=np.minimum(T,lens)
    rng=np.random.default_rng(seed+5208); ph=rng.integers(2**62,size=n); hv=rng.integers(2**62,size=n); shards=rng.integers(16,size=n)
    hold=set(r.pick_unseen_holdout_docs(off,meta,ph,160,seed,T,prefer_res1=True)); h=np.isin(np.arange(n),list(hold)); assert hold
    rv,_,inst,*_=meta; by=defaultdict(list)
    for i in np.flatnonzero(~h): by[inst[i] or f'__h_{int(ph[i])}'].append(i)
    med=int(np.median(lens[~h])); sib=~h.copy()
    for g in by.values(): sib[max(g,key=lambda i:(rv[i]==1,-abs(int(lens[i])-med),-i))]=False
    def report(weights):
        z=float(weights.sum());return dict(tokens=z,sibling=float(weights[sib].sum()/z),resolved=float(weights[rv==1].sum()/z))
    rows=[]; fullm=[]; dist=[]
    masses=[]
    for impl in (r,candidate):
        p,rid,st=impl.compute_selection_plan(off,meta,ph,hold,T,True,.75,.5,.16,.22)
        masses.append(np.asarray([np.sum((p*eff)[rv==x]) for x in np.unique(rv)]))
        assert all(st[k] for k in ('use_inst','use_repo','use_res')) and not p[h].any()
        rs=r.GoldenEpochResampler(p,rid,hold,seed+777,force_one_per_repo=True); m=rs.sample_mask(0); assert not m[h].any()
        bins,bounds,cost=r.pack_epoch_sharded_bins(off,T,shards,16,rs,hv,True,8192,0,layer_windows=[-1 if i%6==3 else 1024 for i in range(18)])
        assert sorted(s for row in bins for s,_,_,_ in row)==list(np.flatnonzero(m))
        perm=r.build_serpentine_workmatched_perm(bounds,cost,8,1,64,seed+1000,0); assert len(perm)>=4096
        w=np.zeros(n,dtype=np.int64)
        for j in perm[:4096]:
            for s,lo,hi,_ in bins[j]: w[s]+=hi-lo
        assert not w[h].any(); fw=m*eff; rm=np.bincount(rid,weights=fw); dist.append(rm/rm.sum()); fullm.append(m)
        forced=p.copy();forced[rs.always_idx]=1.
        rows.append(dict(arm=impl.__name__,clip_docs=int((p==1).sum()),forced_docs=len(rs.always_idx),holdout=len(hold),selected=int(m.sum()),bins=len(bins),nominal=report(p*eff),forced_expected=report(forced*eff),realized=report(fw),prefix=report(w)))
    a,b=rows; ds=b['realized']['sibling']-a['realized']['sibling']; dpre=b['prefix']['sibling']-a['prefix']['sibling']; dt=b['realized']['tokens']/a['realized']['tokens']-1; dr=b['realized']['resolved']-a['realized']['resolved']
    mass_err=float(np.max(abs(masses[1]-masses[0])/np.maximum(masses[0],1)))
    drp=b['prefix']['resolved']-a['prefix']['resolved']
    return dict(group_mass_error=mass_err,delta_prefix_resolved=drp,seed=seed,arms=rows,docs_changed=int((fullm[0]^fullm[1]).sum()),repo_tv=.5*float(abs(dist[0]-dist[1]).sum()),delta_full=ds,delta_prefix=dpre,delta_resolved=dr,relative_tokens=dt,passed=ds>=.02 and dpre>=.02 and abs(dt)<=.01 and abs(dr)<=.005 and abs(drp)<=.02 and mass_err<=1e-6)


if __name__=='__main__':
    fixture()
    off=np.load('/data/train/offsets.npy',allow_pickle=False); meta,_,err=r.AsyncMetadataScanner('/data/train',len(off),timeout_s=900).join(); assert meta is not None,err
    for seed in (0,57,149): print(json.dumps(audit(off,meta,seed)),flush=True)
