"""Allocation screen only: no workers, model, or dataset changes. Pass control runtime, panel tokenizer, new JSON."""
import hashlib,json,os,sys,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
runtime,cache,out=map(Path,sys.argv[1:]);sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((runtime/'train.py').read_bytes())=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6'
assert sha(cache.read_bytes())=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(runtime));import train as tr

def partitions(lengths):
    edges=np.r_[0,np.cumsum(lengths,dtype=np.int64)]; ans=[0]; n=len(lengths)
    assert n>=8 and min(lengths)>0
    for k in range(1,8):
        # Compare distances in integer arithmetic, tie goes to smaller document index.
        j=int(np.searchsorted(edges,(int(edges[-1])*k+7)//8));b=min((j-1,j),key=lambda i:(abs(int(edges[i])*8-int(edges[-1])*k),i));ans.append(int(np.clip(b,ans[-1]+1,n-(8-k))))
    bounds=[np.linspace(0,n,9,dtype=np.int64).tolist(),ans+[n]]
    assert all(x[0]==0 and x[-1]==n and min(np.diff(x))>0 for x in bounds);return bounds

def compare(lengths,work):
    out={}
    for name,b in zip(('docs','tokens'),partitions(lengths)):
        loads=[float(np.sum(work[i:j])) for i,j in zip(b,b[1:])];assert np.isclose(sum(loads),np.sum(work));out[name]=dict(bounds=b,loads=loads,max_over_mean=max(loads)/np.mean(loads))
    out['max_change_pct']=100*(max(out['tokens']['loads'])/max(out['docs']['loads'])-1);return out

src,off=tr.load_source_tokens('/data/train');lens=off[:,1]-off[:,0];raw={}
for frac in (1.,.75,.55):
    sub=lens[np.linspace(0,len(off)-1,round(frac*len(off)),dtype=np.int64)];raw[str(frac)]=compare(sub,sub)
dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json');tok=tr.M.CopyTikTok.load(str(cache));tag=tr.ToolArgsTokenTagger(tok);docs=[];ns=[]
for i in np.linspace(0,len(off)-1,256,dtype=np.int64):
    text,bos,eos=dec.decode_body(src,*off[i]);ids=tok.encode_to_numpy(text);ids=np.r_[tok.bos_id,ids] if bos else ids;docs.append(np.asarray(ids,dtype=np.int64));ns.append(len(ids)+int(eos))
ns=np.array(ns);ref=None;timings=[]
for reverse in (False,True,True,False):
    h=[None]*len(docs);cost=np.zeros(len(docs))
    for i in (reversed(range(len(docs))) if reverse else range(len(docs))):
        t=time.process_time_ns();a=tag.tag_session_slice(docs[i],0,int(ns[i]));cost[i]=(time.process_time_ns()-t)*1e-9;h[i]=hashlib.sha256(a).digest()
    digest=sha(b''.join(h));assert ref is None or digest==ref;ref=digest;timings.append(compare(ns,cost))
with out.open('x') as f:json.dump(dict(source=raw,panel_tokens=compare(ns,ns),panel_cpu=timings,docs=len(docs),positions=int(sum(ns)),digest=ref),f,indent=2);f.write('\n')
