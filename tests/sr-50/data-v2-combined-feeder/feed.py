"""Measure first 64 pops from two native workers; digest windows outside timed region."""
import copy,inspect,textwrap,types
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
arm=sys.argv[1];assert arm in ('bytejoin','both');runtime,cache,out=map(Path,sys.argv[2:]); sha=lambda b:hashlib.sha256(b).hexdigest()
pin=sha((runtime/'train.py').read_bytes()); assert pin=='3075ca5e2eafcb6cb1a456118b671c88bbdd9a94b00dd66925ec9d146feead31'
assert sha((runtime/'extra_stream.py').read_bytes())=='afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0'
assert sha(cache.read_bytes())=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(runtime));import train as tr
import extra_stream as es
import numpy as np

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

tok=tr.M.CopyTikTok.load(str(cache));tag=tr.ToolArgsTokenTagger(tok); assert tag.enabled
if arm=='both':tag=sliced(tr,tag)
info=es.auto_discover_subsets('/data/train'); results={};T=32768
for rank in (2,5):
    s=es.ExtraWindowStream('/data/train',tok,tag,rank=rank,world=8,seed=31337,discovered_info=info,target_T=T,n_workers=2,max_queue=40)
    windows=[]; c=time.process_time();w=time.monotonic(); assert s.start();workers=s._threads[:];assert len(workers)==2
    try:
        while len(windows)<64:
            assert time.monotonic()-w<120 and all(t.is_alive() for t in workers)
            win=s.try_pop_window(T)
            if win is None: time.sleep(.002); continue
            windows.append(win)
        wall=time.monotonic()-w;cpu=time.process_time()-c
    finally:s.stop()
    assert not any(t.is_alive() for t in workers) and s.wins_popped==64
    hashes=[];counts=np.zeros(9,np.int64)
    for win in windows:
        assert all(a.shape==(T,) for a in win); ids,cats,elig=win
        assert (ids.dtype,cats.dtype,elig.dtype)==(np.int64,np.uint8,np.bool_)
        hashes.append(sha(b''.join(hashlib.sha256(a).digest() for a in win)));counts+=np.bincount(cats[elig],minlength=9)
    results[rank]=dict(cpu=cpu,wall=wall,eligible_categories=counts.tolist(),ordered_windows=hashes)
with out.open('x') as f:json.dump(dict(arm=arm,train_sha256=pin,ranks=results),f);f.write('\n')
