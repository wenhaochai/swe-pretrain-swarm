"""Equal-input packing simulation using actual v2 lengths, crops and argument masks."""
import contextlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import train as t

def groups(docs,T,cap):
    bins=[];windows=[]
    for i,(length,_,long) in enumerate(docs):
        if long:
            windows.append([i]);continue
        fits=[j for j,(used,_) in enumerate(bins) if used+length<=T]
        if fits:j=max(fits,key=lambda j:bins[j][0])
        else:
            if len(bins)==cap:
                j=max(range(cap),key=lambda j:bins[j][0]);windows.append(bins.pop(j)[1])
            bins.append((0,[]));j=len(bins)-1
        used,group=bins[j];group.append(i);bins[j]=(used+length,group)
        if used+length>=T-256:windows.append(bins.pop(j)[1])
    emitted=len(windows);windows.extend(b for _,b in bins)
    assert sorted(i for g in windows for i in g)==list(range(len(docs)))
    assert all(sum(docs[i][0] for i in g)<=T for g in windows)
    return windows,emitted

def layouts(docs,T,cap):
    windows,emitted=groups(docs,T,cap)
    args=sum(docs[i][1] for g in windows[:emitted] for i in g)
    return dict(flushed_windows=len(windows),emitted=emitted,pending=len(windows)-emitted,emitted_args=args,emitted_density=args/(T*emitted),first16_args=sum(docs[i][1] for g in windows[:16] for i in g))

def documents(info,tok,tag,r,w,horizon,lengths):
    s=t.ES.ExtraWindowStream('/data/train',tok,tag,rank=r,world=8,discovered_info=info,target_T=32768,n_workers=2);sched={}
    def capture(*,args,**kwargs):
        i,subs=args;sched[i]=subs;return SimpleNamespace(start=lambda:None)
    with patch.object(t.ES.threading,'Thread',capture):assert s.start()
    subs=sched[w];its={k:s._iter_subset_docs(k) for k in set(subs)};seq=w*1000003;tr={T:[] for T in lengths}
    for i in range(horizon):
        k=subs[(r+w+i)%len(subs)];ids=s._encode_one(next(its[k]));L=len(ids)
        if L<64:continue
        seq+=1
        for T,docs in tr.items():
            n=min(L,T);off=int(((seq*t.ES._GOLDEN+0.13*r)%1.0)*(L-n));v=ids[off:off+n];c=s._tag_doc_slice(ids,off,off+n);elig=np.ones(n,dtype=bool)
            if off:elig[:min(2048,T//4)]=False
            if L<T:assert ids[0]==tok.bos_id and ids[-1]==tok.eos_id
            _,cat,ok=t.build_dense_targets(v[None,:],c[None,:],elig[None,:],tok.eos_id);docs.append((n,int((ok&np.isin(cat,[6,7])).sum()),L>=T))
    return tr

def trace(info,tok,tag,r,w):
    tr=documents(info,tok,tag,r,w,64,(16384,32768))
    return [dict(rank=r,worker=w,T=T,docs=len(d),short=sum(not x[2] for x in d),args=sum(x[1] for x in d),stock=layouts(d,T,1),two=layouts(d,T,2)) for T,d in tr.items()]

def main():
    root='/data/train';info=t.ES.auto_discover_subsets(root);ids,off=t.load_source_tokens(root);dec=t.SourceDecoder('/data/tokenizer/tokenizer.json')
    with contextlib.redirect_stdout(sys.stderr):tok=t.fit_copy_tokenizer(ids,off,dec,target_vocab=32768,fit_docs=2800,seed=0,max_mb=48,extra_gz_paths=list(info['paths'].values()))
    tag=t.ToolArgsTokenTagger(tok);rows=[row for r in (0,1) for w in (0,1) for row in trace(info,tok,tag,r,w)];tot={}
    ref=json.loads((HERE.parent/'data-extra-packed-density/results.json').read_text());ref={(x['rank'],x['worker'],x['T']):x['args'] for x in ref['rows']}
    for x in rows:assert x['stock']['emitted']>=16 and x['stock']['first16_args']==ref[x['rank'],x['worker'],x['T']]
    for T in (16384,32768):
        part=[x for x in rows if x['T']==T];tot[T]={k:sum(x[k]['flushed_windows'] for x in part) for k in ('stock','two')}
    print(json.dumps(dict(rows=rows,flushed=tot,gate=all(v['two']<=0.95*v['stock'] for v in tot.values()),scope='64 accepted TRAIN docs per worker, same documents at both lengths. Count model of contiguous whole short documents with EOS-delimited boundaries, unchanged individual long crops. Final partial bins flushed for matched coverage; reference normally leaves them pending. Not exact ordering, equal context, throughput or BPB.'),indent=2))

if __name__=='__main__':main()
