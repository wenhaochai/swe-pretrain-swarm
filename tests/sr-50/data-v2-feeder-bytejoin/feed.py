"""Measure first 64 pops from two native workers; digest windows outside timed region."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
runtime,cache,out=map(Path,sys.argv[1:]); sha=lambda b:hashlib.sha256(b).hexdigest()
pin=sha((runtime/'train.py').read_bytes()); assert pin in ('a6626f2d1b230f49934ea50c7da4825ca9371f8e0ea75699ac307c10e70d77f6','3075ca5e2eafcb6cb1a456118b671c88bbdd9a94b00dd66925ec9d146feead31')
assert sha((runtime/'extra_stream.py').read_bytes())=='afb09f76f98c7180cd93f31963a2f42610c2d694675984039b1e492ca67ce6b0'
assert sha(cache.read_bytes())=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
sys.path.insert(0,str(runtime));import train as tr
import extra_stream as es
import numpy as np

tok=tr.M.CopyTikTok.load(str(cache));tag=tr.ToolArgsTokenTagger(tok); assert tag.enabled
info=es.auto_discover_subsets('/data/train'); results={};T=32768
for rank in (1,6):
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
with out.open('x') as f:json.dump(dict(train_sha256=pin,ranks=results),f);f.write('\n')
