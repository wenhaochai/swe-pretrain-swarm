"""CPU-only matched byte-join test. Pass train-panel tokenizer and output JSON path."""
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap
import time
import types

os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
REF=Path('/opt/start/data_ref');sys.path.insert(0,str(REF))
assert hashlib.sha256((REF/'train.py').read_bytes()).hexdigest()=='468cad8f85f04e5fd7aa5982c8df2695d2ca933d5b627c564c69afe6383a7b95'
import train as tr
import extra_stream as es

cache,out=map(Path,sys.argv[1:]);assert hashlib.sha256(cache.read_bytes()).hexdigest()=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
tok=tr.M.CopyTikTok.load(str(cache)); native=tr.ToolArgsTokenTagger(tok);assert native.enabled
candidate=copy.copy(native);c=time.perf_counter();candidate.pb_obj=np.asarray(native.pb,dtype=object);create_s=time.perf_counter()-c
assert candidate.pb_obj.ndim==1 and all(type(x) is bytes for x in native.pb)
old='b"".join(pb[int(t)] for t in body_ids)';new='b"".join(self.pb_obj[body_ids].tolist())'
src=textwrap.dedent(inspect.getsource(tr.ToolArgsTokenTagger.tag_session_slice));assert src.count(old)==1
ns={};exec(compile(src.replace(old,new),'<v2-bytejoin>','exec'),tr.__dict__,ns);candidate.tag_session_slice=types.MethodType(ns['tag_session_slice'],candidate)
for dt in [np.uint16,np.int64]:
    pieces=[b'',b'\x00',b'\xff\x00',b'a',b'a\x00'];table=np.asarray(pieces,dtype=object)
    for seq in [[],[0,4,1,0,2,3,2],list(range(5))*1000]:
        ids=np.array(seq,dtype=dt);assert b''.join(table[ids].tolist())==b''.join(pieces[int(t)] for t in ids)

info=es.auto_discover_subsets('/data/train');keys=sorted(k for k,_ in info['weights']); assert keys
cases=[]; docs=[]
for r in [1,6]:
    reader=es.ExtraWindowStream('/data/train',tok,native,rank=r,world=8,discovered_info=info,seed=31337)
    for k in keys:
        it=reader._iter_subset_docs(k)
        try:
            for _ in range(6):
                ids=reader._encode_one(next(it));ids=ids[:-1] if len(ids) and ids[-1]==tok.eos_id else ids; assert len(ids)>0
                docs.append(ids);cases.append((r,k))
        finally:it.close()

oracles=[];categories=np.zeros(9,dtype=np.int64);counts={str(r):sum(z==r for z,_ in cases) for r in [1,6]}
for i,ids in enumerate(docs):
    a=native.tag_session_slice(ids,0,len(ids));b=candidate.tag_session_slice(ids,0,len(ids));assert np.array_equal(a,b)
    lo=len(ids)//3;hi=min(len(ids),lo+32768);assert np.array_equal(candidate.tag_session_slice(ids,lo,hi),a[lo:hi]);oracles.append(hashlib.sha256(a).digest());categories+=np.bincount(a,minlength=9)
assert categories.sum()==sum(map(len,docs)) and (categories>0).all()
# Pre-warmed, corpus acquisition and verification outside timed blocks. Each invocation returns a full session's labels.
runs=[]
for rev in [False,True]:
    for name in ['native','candidate','candidate','native']:
        tag=native if name=='native' else candidate; ix=range(len(docs)-1,-1,-1) if rev else range(len(docs));cpu=time.process_time();wall=time.perf_counter();n=0
        for i in ix:n+=len(tag.tag_session_slice(docs[i],0,len(docs[i])))
        runs.append(dict(arm=name,reverse=rev,wall=time.perf_counter()-wall,cpu=time.process_time()-cpu,positions=n));assert n==int(categories.sum())
res=dict(status='complete',sources=info['weights'],docs_by_rank=counts,category_counts=categories.tolist(),positions=int(categories.sum()),category_sha256=hashlib.sha256(b''.join(oracles)).hexdigest(),table_pointer_bytes=candidate.pb_obj.nbytes,table_build_wall_s=create_s,runs=runs)
with out.open('x') as f:json.dump(res,f,indent=2);f.write('\n')
