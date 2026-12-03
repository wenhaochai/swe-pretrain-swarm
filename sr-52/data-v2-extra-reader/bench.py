"""Compare gzip read-ahead under stock extra selection, with exact output checks."""
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import io
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter_ns as now
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v2-control15/recipe'))
import extra_stream as es


def smaller(path):
    if es._HAS_PA:
        with es._pa.input_stream(path,compression='gzip') as raw, io.BufferedReader(raw,buffer_size=256*1024) as buf:
            yield from buf
    else:
        with gzip.open(path,'rb') as raw, io.BufferedReader(raw,buffer_size=256*1024) as buf:
            yield from buf


def measure(info,rank,small):
    s=es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=rank,world=8,discovered_info=info)
    phase=Counter();read=smaller if small else es._open_gz_lines
    def lines(path):
        gen=read(path)
        try:
            while True:
                t=now()
                try:raw=next(gen)
                except StopIteration:return
                finally:phase['line']+=now()-t
                phase['raw_rows']+=1; yield raw
        finally:gen.close()
    def timed(key,func):
        def wrap(*args):
            t=now()
            try:return func(*args)
            finally:phase[key]+=now()-t
        return wrap
    schedules=[[],[]]; assert s._n_workers==2
    for j,(sub,w) in enumerate(s._subset_weights):schedules[j%2].extend([sub]*w)
    out=[];total=0
    with ExitStack() as stack:
        stack.enter_context(patch.object(es,'_open_gz_lines',lines));stack.enter_context(patch.object(es,'_fast_accept_raw_line',timed('fast',es._fast_accept_raw_line)));stack.enter_context(patch.object(es,'json',SimpleNamespace(loads=timed('json',json.loads))))
        its=[{sub:stack.enter_context(__import__('contextlib').closing(s._iter_subset_docs(sub))) for sub in set(b)} for b in schedules]
        for j in range(32):
            k=j%2;b=schedules[k];sub=b[(rank+k+j//2)%len(b)]; t=now();txt=next(its[k][sub]); total+=now()-t
            out.append(hashlib.sha256(txt.encode()).digest())
    assert s.docs_kept==32; phase['total']=total;phase['owned_rows']=s.docs_read;phase['other']=total-sum(phase[k] for k in ('line','fast','json'));return out,dict(phase)


if __name__=='__main__':
    info=es.auto_discover_subsets('/data/train')
    for rank in (0,3):
        rows=[[],[]];expected=None
        for rep in range(3):
            for arm in ((0,1) if (rep+rank)%2==0 else (1,0)):
                digest,row=measure(info,rank,arm);key=(digest,row['raw_rows'],row['owned_rows']);expected=key if expected is None else expected;assert key==expected;rows[arm].append(row)
        ratio=median(r['total'] for r in rows[1])/median(r['total'] for r in rows[0]);print(json.dumps(dict(rank=rank,docs=32,pyarrow=es._HAS_PA,rows=rows,ratio=ratio)),flush=True)
