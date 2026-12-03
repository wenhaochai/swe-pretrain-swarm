"""Fixed-input short-pack screen; long crops bypass packs in the native producer."""
import hashlib,json,os,sys
from pathlib import Path
import numpy as np
runtime,cache,out=map(Path,sys.argv[1:]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(runtime/'train.py')=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6' and sha(runtime/'extra_stream.py')=='afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0' and sha(cache)=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(runtime));import train as tr,extra_stream as es
T=32768;tok=tr.M.CopyTikTok.load(str(cache));tag=tr.ToolArgsTokenTagger(tok);info=es.auto_discover_subsets('/data/train');rows=[]
def summarize(docs,slots):
    packs=[[] for _ in range(slots)];used=[0]*slots;counts=np.zeros(9,np.int64);windows=0;padding=0;emitted=[]
    def flush(j):
        nonlocal windows,padding
        ids=np.full(T,tok.bos_id,np.int64);cats=np.zeros(T,np.uint8);elig=np.zeros(T,bool);pos=0
        for i in packs[j]:
            x,c=docs[i];end=pos+len(x);ids[pos:end]=x;cats[pos:end]=c;elig[pos:end]=True;pos=end;emitted.append(i)
        assert pos==used[j] and pos;es._pad_tail_2048(ids,pos,T,tok.eos_id);_,role,m=tr.build_dense_targets(ids[None,:],cats[None,:],elig[None,:],tok.eos_id);counts[:]+=np.bincount(role[m],minlength=9);windows+=1;padding+=T-pos;packs[j]=[];used[j]=0
    for i,(x,_) in enumerate(docs):
        fits=[j for j,u in enumerate(used) if u+len(x)<=T];j=max(fits or range(slots),key=used.__getitem__)
        if not fits:flush(j)
        packs[j].append(i);used[j]+=len(x)
        if used[j]>=T-256:flush(j)
    pre=windows
    for j,u in enumerate(used):
        if u:flush(j)
    assert sorted(emitted)==list(range(len(docs))) and padding==windows*T-sum(len(x) for x,_ in docs)
    return dict(windows=windows,pre_tail=pre,padding=padding,valid_roles=counts.tolist())
for rank in (2,5):
    s=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,seed=31337,target_T=T,discovered_info=info);buckets=[[],[]];assert s._n_workers==2
    for i,(k,w) in enumerate(s._subset_weights):buckets[i%2].extend([k]*w)
    for wid,sched in enumerate(buckets):
        its={k:s._iter_subset_docs(k) for k in sorted(set(sched))};docs=[];long=tiny=0
        try:
            for i in range(96):
                k=sched[(rank+wid+i)%len(sched)];x=s._encode_one(next(its[k]));L=len(x)
                if L<64:tiny+=1
                elif L>=T:long+=1
                else:
                    assert x[0]==tok.bos_id and x[-1]==tok.eos_id;docs.append((x,s._tag_doc_slice(x,0,L)))
        finally:
            for it in its.values():it.close()
        a,b=[summarize(docs,j) for j in (1,2)];assert a['valid_roles']==b['valid_roles'];rows.append(dict(rank=rank,worker=wid,short=len(docs),long=long,tiny=tiny,native=a,two=b));print(rank,wid,len(docs),a['windows'],b['windows'],flush=True)
with out.open('x') as f:json.dump(dict(T=T,rows=rows),f,indent=2);f.write('\n')
