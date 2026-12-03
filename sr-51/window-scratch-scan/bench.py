"""Compare stock memmap expression, zero-copy ndarray views, and reusable scratch."""
import json,time
from pathlib import Path
import numpy as np
from scan import Scan
from pick import choose

def parity(a,b):assert a[:2]==b[:2] and np.array_equal(a[2],b[2])

def measure(raw,cats,toks,eos,out):
    ns=time.perf_counter_ns;cpu=time.thread_time_ns
    def now():return np.array([ns(),cpu()],dtype=np.int64)
    def plan(T,fn):return raw(T,0,fn,128,([1024]*5+[-1])*4)
    refs=[plan(t,choose) for t in (16384,32768)];rows=[]
    from itertools import permutations
    modes=('direct','view','scratch');orders=[modes,*permutations(modes)]
    for order in orders:
        for mode in order:
            begin=now()
            if mode=='direct':fn=choose
            elif mode=='view':
                c,x=np.asarray(cats),np.asarray(toks);fn=lambda *a:choose(*a,c,x,eos)
            else:fn=Scan(cats,toks,eos).choose
            a=plan(16384,fn);mid=now();b=plan(32768,fn);end=now();parity(refs[0],a);parity(refs[1],b)
            rows.append(dict(mode=mode,total_ms=((end-begin)/1e6).tolist(),t16_ms=((mid-begin)/1e6).tolist(),t32_ms=((end-mid)/1e6).tolist()));del fn
    with (Path(out)/'scan-timing.json').open('x') as f:json.dump(rows[3:],f,indent=2)
    return Scan(cats,toks,eos)
