"""Fixed causal smoothed bigram comparison on training split only; no reusable fitted artifacts."""
import hashlib,json,os,sys
from collections import Counter
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
runtime,cache,out=map(Path,sys.argv[1:]);sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((runtime/'train.py').read_bytes())=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6' and sha((runtime/'extra_stream.py').read_bytes())=='afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0'
assert sha(cache.read_bytes())=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(runtime));import train as tr
import extra_stream as es
T=32768;tok=tr.M.CopyTikTok.load(str(cache));tag=tr.ToolArgsTokenTagger(tok);info=es.auto_discover_subsets('/data/train');V=tok.vocab_size;stats=Counter();unique=set();train=[];held=[];tr_repos=set();he_repos=set()
def window(ids,full,off):
    x=ids[off:off+T];e=np.ones((1,T),bool)
    if off:e[0,:2048]=False
    y,c,m=tr.build_dense_targets(x[None,:],full[None,off:off+T],e,tok.eos_id);return x[m].astype(np.uint32),y[m].astype(np.uint32),c[m]
for rank in (0,7):
    s=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,seed=31337,target_T=T,discovered_info=info);buckets=[[],[]]
    for i,(k,w) in enumerate(s._subset_weights):buckets[i%2].extend([k]*w)
    for wid,sched in enumerate(buckets):
        keys=sorted(set(sched));seen=Counter();iters={k:s._iter_subset_docs(k) for k in keys};j=(rank+wid)%len(sched);seq=wid*1000003
        try:
            while any(seen[k]<32 for k in keys):
                k=sched[j];j=(j+1)%len(sched);it=iters[k];text=next(it);local=it.gi_frame.f_locals;assert text is local['txt'];obj=local['obj'];ids=s._encode_one(text);seen[k]+=1;L=len(ids);seq+=int(L>=64)
                if seen[k]>32:continue
                stats['records']+=1;repo=es.canon_repo_key(obj.get('repo_key','') or obj.get('repo',''))
                if not repo:stats['unknown']+=1;continue
                h=sha(text.encode());
                if h in unique:stats['duplicate']+=1;continue
                unique.add(h)
                if L<T:stats['short']+=1;continue
                a=int(((seq*es._GOLDEN+.13*rank)%1)*(L-T));n=L-T+1;b=(a+n//2)%n;full=s._tag_doc_slice(ids,0,L);first=window(ids,full,a)
                if int(sha(repo.encode())[:8],16)%4==0:
                    he_repos.add(repo);x,y,c=first;m=(c==6)|(c==7);held.append((x[m],y[m],c[m]));continue
                tr_repos.add(repo);second=window(ids,full,b);choose=np.count_nonzero((second[2]==6)|(second[2]==7))>np.count_nonzero((first[2]==6)|(first[2]==7));stats['switches']+=int(choose);train.append((first[:2],second[:2] if choose else first[:2]))
        finally:
            for it in iters.values():it.close()
assert not tr_repos&he_repos and stats['records']==64*len(info['weights']);stats.update(dict(train_repos=len(tr_repos),held_repos=len(he_repos),train_docs=len(train),held_docs=len(held),held_arg=sum(len(x) for x,y,c in held)))
passed=len(tr_repos)>=8 and len(he_repos)>=4 and stats['held_arg']>=1000 and stats['switches']>=4;result=dict(stats=stats,gate=passed,arms={})
if passed:
    for arm,name in enumerate(('native','choice')):
        X=np.concatenate([z[arm][0] for z in train]).astype(np.int64);Y=np.concatenate([z[arm][1] for z in train]).astype(np.int64);keys,counts=np.unique(X*V+Y,return_counts=True);ctx=np.bincount(X,minlength=V);uni=np.bincount(Y,minlength=V);result['arms'][name]={};x,y,c=(np.concatenate(col).astype(np.int64) for col in zip(*held));key=x*V+y;i=np.searchsorted(keys,key);j=np.minimum(i,len(keys)-1);joint=np.where((i<len(keys))&(keys[j]==key),counts[j],0);base=(uni[y]+1)/(len(Y)+V);bits=-np.log2((joint+16*base)/(ctx[x]+16));assert np.isfinite(bits).all()
        for role,m in [('all',c>=0),('synth',c==6),('copy',c==7)]:
            nbytes=int(tok.pb_lens[y[m]].sum());result['arms'][name][role]=dict(targets=int(m.sum()),bytes=nbytes,bits_per_piece_byte=float(bits[m].sum()/nbytes) if nbytes else None)
        result['arms'][name]['fit_pairs']=len(X)
with out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
