"""Paired warm-cache full cost including one index build per two plans."""
import json,time
from pathlib import Path
import numpy as np
from index import Index

def parity(a,b):assert a[:2]==b[:2] and np.array_equal(a[2],b[2])

def measure(raw,cats,toks,eos,out):
    from pick import choose
    ns=time.perf_counter_ns;cpu=time.thread_time_ns
    def now():return np.array([ns(),cpu()],dtype=np.int64)
    def plan(T,mode):return raw(T,0,mode,128,([1024]*5+[-1])*4)
    refs=[plan(T,choose) for T in (16384,32768)];rows=[]
    for mode in ('index','direct')+('direct','index','index','direct')*3:
        start=now();idx=Index(cats,toks,eos) if mode=='index' else None;built=now();fn=idx.choose if idx else choose
        a=plan(16384,fn);mid=now();b=plan(32768,fn);end=now();parity(refs[0],a);parity(refs[1],b)
        rows.append(dict(mode=mode,build_ms=((built-start)/1e6).tolist(),t16_ms=((mid-built)/1e6).tolist(),t32_ms=((end-mid)/1e6).tolist(),total_ms=((end-start)/1e6).tolist()));del fn,idx
    idx=Index(cats,toks,eos);r=dict(tokens=len(toks),array_bytes=idx.bits.nbytes+idx.prefix.nbytes,trials=rows[2:]);(Path(out)/'index-timing.json').write_text(json.dumps(r,indent=2));return idx
