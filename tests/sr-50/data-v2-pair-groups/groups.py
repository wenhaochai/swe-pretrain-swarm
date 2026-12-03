"""Train-only functional and timing screen, no runtime patch shipped."""
import copy, hashlib, inspect, json, os, sys, textwrap, time, types
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np

runtime,cache,out=map(Path,sys.argv[1:]);assert hashlib.sha256((runtime/'train.py').read_bytes()).hexdigest()=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6'
assert hashlib.sha256(cache.read_bytes()).hexdigest()=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(runtime));import train as tr
import extra_stream as es

def grouped(bg,i_arg,cat):
    order=np.argsort(bg,kind='stable'); keys=bg[order]
    starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1]; counts=np.diff(np.r_[starts,len(bg)])
    groups=np.empty(len(bg),dtype=np.intp);groups[order]=np.repeat(np.arange(len(starts)),counts)
    ga=groups[i_arg]; first=order[starts]; cat[i_arg[first[ga]<i_arg]+1]=7
    last=np.full(len(starts),-1,dtype=np.intp);np.maximum.at(last,ga,i_arg)
    src=np.flatnonzero((counts[groups]<=24)&(np.arange(len(bg))<last[groups]))
    mask=np.zeros(len(bg)+1,dtype=bool);mask[src]=True;mask[src+1]=True
    cat[mask&((cat==0)|(cat==3))]=8

# Scalar independent oracle: overlaps count; both tokens of earlier rare pairs may be sources.
rng=np.random.default_rng(498)
def fixture(bg,args):
    args=np.asarray(args,dtype=np.intp);initial=rng.choice([0,3,4],len(bg)+1).astype(np.uint8);initial[args+1]=6
    cat=initial.copy();grouped(bg,args,cat);expected=initial.copy();src=set()
    for i in args:
        pos=np.flatnonzero(bg==bg[i]);prior=pos[pos<i]
        if len(prior):expected[i+1]=7
        if len(pos)<=24:
            for j in prior:src.update((j,j+1))
    for j in src:
        if initial[j] in (0,3):expected[j]=8
    assert np.array_equal(cat,expected)
for n in (1,2,23,24,25,26):fixture(np.full(n,2**30,np.int64),[n-1]);fixture(np.zeros(n,np.int64),np.arange(n))
for n in range(2,100):fixture(rng.integers(0,9,size=n),np.flatnonzero(rng.random(n)<.35))

tok=tr.M.CopyTikTok.load(str(cache));native=tr.ToolArgsTokenTagger(tok);candidate=copy.copy(native)
src=textwrap.dedent(inspect.getsource(tr.ToolArgsTokenTagger.tag_session_slice));lo=src.index('        arg_keys =');hi=src.index('\n    return full_cat',lo)
src=src[:lo]+'        grouped(bg_canon, i_arg, full_cat[:n_ids])\n'+src[hi:];ns={};exec(compile(src,'<pair-groups>','exec'),dict(tr.__dict__,grouped=grouped),ns);candidate.tag_session_slice=types.MethodType(ns['tag_session_slice'],candidate)
info=es.auto_discover_subsets('/data/train');docs=[]; hashes=[]
for rank in (1,6):
    stream=es.ExtraWindowStream('/data/train',tok,native,rank=rank,world=8,discovered_info=info,seed=31337)
    for k in sorted(k for k,_ in info['weights']):
        it=stream._iter_subset_docs(k)
        try:
            for _ in range(6):
                x=stream._encode_one(next(it));docs.append(x[:-1] if x[-1]==tok.eos_id else x)
        finally:it.close()
for x in docs:
    a=native.tag_session_slice(x,0,len(x));b=candidate.tag_session_slice(x,0,len(x));assert np.array_equal(a,b);hashes.append(hashlib.sha256(a).digest());lo=len(x)//3;hi=min(len(x),lo+32768);assert np.array_equal(a[lo:hi],candidate.tag_session_slice(x,lo,hi))
digest=hashlib.sha256(b''.join(hashes)).hexdigest();assert digest=='d48d952a01c141fe3d4986bdb7ee9b3ba24e106f83f727bd4568d1fc0dbab415'
runs=[]
for rev in (False,True):
    for arm in (native,candidate,candidate,native):
        c=time.process_time();w=time.monotonic();size=sum(len(arm.tag_session_slice(x,0,len(x))) for x in (docs[::-1] if rev else docs));runs.append(dict(arm='control' if arm is native else 'grouped',reverse=rev,cpu=time.process_time()-c,wall=time.monotonic()-w));assert size==1939480
with out.open('x') as f:json.dump(dict(docs=len(docs),positions=size,category_sha256=digest,fixtures=110,runs=runs),f,indent=2);f.write('\n')
