"""Paired 32K crop exposure on finite train-only extra prefixes; no parameter training."""
import hashlib,json,os,sys,time
from collections import Counter
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
runtime,cache,out=map(Path,sys.argv[1:]);sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((runtime/'train.py').read_bytes())=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6' and sha((runtime/'extra_stream.py').read_bytes())=='afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0'
assert sha(cache.read_bytes())=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(runtime));import train as tr
import extra_stream as es
T=32768;tok=tr.M.CopyTikTok.load(str(cache));tag=tr.ToolArgsTokenTagger(tok);info=es.auto_discover_subsets('/data/train');results={};sums=Counter();cost=[0.,0.]

def count(ids,cats,off):
    x=ids[off:off+T];e=np.ones((1,T),bool)
    if off:e[0,:2048]=False
    _,role,valid=tr.build_dense_targets(x[None,:],cats[None,:],e,tok.eos_id);return np.bincount(role[valid],minlength=9)

for rank in (2,5):
    s=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,seed=31337,target_T=T,discovered_info=info);assert s._n_workers==2
    buckets=[[],[]]
    for i,(k,w) in enumerate(s._subset_weights):buckets[i%2].extend([k]*w)
    for wid,sched in enumerate(buckets):
        keys=sorted(set(sched));seen=Counter();iters={k:s._iter_subset_docs(k) for k in keys};j=(rank+wid)%len(sched);seq=wid*1000003
        try:
            while any(seen[k]<12 for k in keys):
                k=sched[j];j=(j+1)%len(sched);ids=s._encode_one(next(iters[k]));seen[k]+=1;L=len(ids);seq+=int(L>=64)
                if seen[k]>12:continue  # consume/advance native cursor but not a panel observation
                h=results.setdefault(f'{rank}:{k}',Counter());h['docs']+=1
                if L<T:h['short']+=1;continue
                h['long']+=1;n=L-T+1;a=int(((seq*es._GOLDEN+.13*rank)%1)*(L-T));b=(a+n//2)%n
                # Compare one native slice vs one full tagging plus two views, alternate which goes first.
                for whole in ((0,1) if sum(z['long'] for z in results.values())%2 else (1,0)):
                    t=time.process_time()
                    if whole:full=s._tag_doc_slice(ids,0,L)
                    else:native=s._tag_doc_slice(ids,a,a+T)
                    cost[whole]+=time.process_time()-t
                assert np.array_equal(native,full[a:a+T]);ca=count(ids,native,a);cb=count(ids,full[b:b+T],b);delta=int(sum(cb[6:8])-sum(ca[6:8]));chosen=cb if delta>0 else ca
                h['switched']+=int(delta>0);h['tie']+=int(delta==0);h['displacement_sum']+=abs(a-b)*int(delta>0)
                for label,counts in [('native',ca),('alternate',cb),('chosen',chosen)]:
                    h[label+'_valid']+=int(sum(counts));h[label+'_synth']+=int(counts[6]);h[label+'_copy']+=int(counts[7])
        finally:
            for it in iters.values():it.close()
for h in results.values():sums.update(h)
assert sums['docs']==12*2*len(info['weights']) and sums['long']>0
with out.open('x') as f:json.dump(dict(T=T,results=results,total=sums,tag_cpu_s_native_full=cost),f,indent=2);f.write('\n')
