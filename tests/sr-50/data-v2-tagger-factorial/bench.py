"""2 x 2 CPU tagger screen; exact control and bytejoin trainers, test-only span variant of each."""
import copy,hashlib,importlib.util,inspect,json,os,sys,textwrap,time,types
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
control,bytejoin,cache,out=map(Path,sys.argv[1:]);sha=lambda b:hashlib.sha256(b).hexdigest()
assert sha((control/'train.py').read_bytes())=='a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6'
assert sha((bytejoin/'train.py').read_bytes())=='3075ca5e2eafcb6cb1a456118b671c88bbdd9a94b00dd66925ec9d146feead31'
assert sha(cache.read_bytes())=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(control));import train as tr
import extra_stream as es
sp=importlib.util.spec_from_file_location('bytejoin_train',bytejoin/'train.py');bt=importlib.util.module_from_spec(sp);sys.modules[sp.name]=bt;sp.loader.exec_module(bt)

def paint(body,last,valid,spans,label):
    for start,end in spans:
        lo=last.searchsorted(start);hi=last.searchsorted(end)
        body[lo:hi]=label
    body[~valid]=4

def sliced(m,base):
    tag=copy.copy(base);src=textwrap.dedent(inspect.getsource(m.ToolArgsTokenTagger.tag_session_slice));lo=src.index('                is_sc =');hi=src.index('\n            full_cat[c_start:q + 1]',lo)
    src=src[:lo]+'''                if tc_spans:
                    paint(body_cat,last_b,valid_tok,tc_spans,5)
                if arg_spans:
                    paint(body_cat,last_b,valid_tok,arg_spans,6)
'''+src[hi:];ns={};exec(compile(src,'<sliced>','exec'),dict(m.__dict__,paint=paint),ns);tag.tag_session_slice=types.MethodType(ns['tag_session_slice'],tag);return tag

tok=tr.M.CopyTikTok.load(str(cache));ctl=tr.ToolArgsTokenTagger(tok);bj=bt.ToolArgsTokenTagger(tok);arms=[ctl,bj,sliced(tr,ctl),sliced(bt,bj)];names=['control','bytejoin','slices','both']
info=es.auto_discover_subsets('/data/train');docs=[]
for rank in (2,5):
    stream=es.ExtraWindowStream('/data/train',tok,ctl,rank=rank,world=8,discovered_info=info,seed=31337)
    for k in sorted(k for k,_ in info['weights']):
        it=stream._iter_subset_docs(k)
        try:
            for _ in range(6):
                x=stream._encode_one(next(it));docs.append(x[:-1] if x[-1]==tok.eos_id else x)
        finally:it.close()
hashes=[];counts=np.zeros(9,dtype=np.int64)
for x in docs:
    a=ctl.tag_session_slice(x,0,len(x));counts+=np.bincount(a,minlength=9);hashes.append(hashlib.sha256(a).digest());lo=len(x)//3;hi=min(len(x),lo+32768)
    for tag in arms[1:]:assert np.array_equal(a,tag.tag_session_slice(x,0,len(x))) and np.array_equal(a[lo:hi],tag.tag_session_slice(x,lo,hi))
assert min(counts)>0; runs=[];size=int(sum(counts))
for block,order in enumerate(((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))):
    seq=docs if block%2==0 else docs[::-1]
    for idx in order:
        tag=arms[idx];c=time.process_time();w=time.monotonic();n=sum(len(tag.tag_session_slice(x,0,len(x))) for x in seq);runs.append(dict(block=block,arm=names[idx],cpu=time.process_time()-c,wall=time.monotonic()-w));assert n==size
with out.open('x') as f:json.dump(dict(ranks=[2,5],docs=len(docs),positions=size,counts=counts.tolist(),category_sha256=sha(b''.join(hashes)),runs=runs),f,indent=2);f.write('\n')
