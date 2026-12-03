"""Compare inverted span search to the SHA-pinned v2 control; no runtime files modified."""
import copy,hashlib,inspect,json,os,sys,textwrap,time,types
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
runtime,cache,out=map(Path,sys.argv[1:]);sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((runtime/'train.py').read_bytes())=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6'
assert sha(cache.read_bytes())=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(runtime));import train as tr
import extra_stream as es

def paint(body,last,valid,spans,label):
    for start,end in spans:
        lo=last.searchsorted(start);hi=last.searchsorted(end)
        body[lo:hi]=label
    # Native only assigns these roles to nonempty pieces. Empty pieces start at reply=4.
    body[~valid]=4

def fixture(lens,pos,tools,args):
    last=np.cumsum(lens,dtype=np.int64)-1;valid=np.array(lens)>0
    got=np.where(valid&(last<pos),3,4);wanted=got.copy()
    for label,spans in [(5,tools),(6,args)]:
        paint(got,last,valid,spans,label)
        for i,b in enumerate(last):
            if valid[i] and b>=pos and any(start<=b<end for start,end in spans):wanted[i]=label
    assert np.array_equal(got,wanted)
fixture([0,2,0,4,0,1,5,0],1,[(1,6),(6,12)],[(1,2),(5,7)]);fixture([],0,[],[])
rng=np.random.default_rng(113)
for _ in range(200):
    lens=rng.integers(0,10,size=rng.integers(1,90));n=sum(lens);pos=int(rng.integers(n+1));spans=lambda:list(zip(*(iter(sorted(rng.integers(pos,n+1,size=12))),)*2));fixture(lens,pos,spans(),spans())

tok=tr.M.CopyTikTok.load(str(cache));native=tr.ToolArgsTokenTagger(tok);candidate=copy.copy(native)
src=textwrap.dedent(inspect.getsource(tr.ToolArgsTokenTagger.tag_session_slice));lo=src.index('                is_sc =');hi=src.index('\n            full_cat[c_start:q + 1]',lo)
src=src[:lo]+'''                if tc_spans:
                    paint(body_cat,last_b,valid_tok,tc_spans,5)
                if arg_spans:
                    paint(body_cat,last_b,valid_tok,arg_spans,6)
'''+src[hi:];ns={};exec(compile(src,'<span-slices>','exec'),dict(tr.__dict__,paint=paint),ns);candidate.tag_session_slice=types.MethodType(ns['tag_session_slice'],candidate)
info=es.auto_discover_subsets('/data/train');docs=[];hashes=[]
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
digest=sha(b''.join(hashes));assert digest=='d48d952a01c141fe3d4986bdb7ee9b3ba24e106f83f727bd4568d1fc0dbab415'
runs=[]
for rev in (False,True):
    for arm in (native,candidate,candidate,native):
        c=time.process_time();w=time.monotonic();size=sum(len(arm.tag_session_slice(x,0,len(x))) for x in (docs[::-1] if rev else docs));runs.append(dict(arm='control' if arm is native else 'slices',reverse=rev,cpu=time.process_time()-c,wall=time.monotonic()-w));assert size==1939480
with out.open('x') as f:json.dump(dict(docs=len(docs),positions=size,category_sha256=digest,fixtures=202,runs=runs),f,indent=2);f.write('\n')
