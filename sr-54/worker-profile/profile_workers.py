"""Scope timers around existing functions inside a forked pass-1 worker."""
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'source-decode/recipe'),'/task']
import train as T


def run_worker(task):
    spec, instrument=task
    _,_,decoder,codec,tagger,_,_=T._FUSED_SETUP_CTX
    cpu={}; wall={}
    def measure(name, fn):
        def call(*args):
            t=time.perf_counter_ns(); c=time.process_time_ns()
            out=fn(*args)
            cpu[name]+=time.process_time_ns()-c; wall[name]+=time.perf_counter_ns()-t
            return out
        return call
    targets=[(decoder,'decode_body','decode'),(T,'_extract_repo_name_str','repo'),(codec,'encode','encode'),
             (tagger,'tag_session_slice','tag'),(T,'_compute_doc_hashes_arr','hash')]
    with ExitStack() as stack:
        if instrument:
            for obj,attr,name in targets:
                cpu[name]=wall[name]=0
                stack.enter_context(patch.object(obj,attr,measure(name,getattr(obj,attr))))
        t=time.perf_counter_ns(); c=time.process_time_ns(); row=T._fused_worker_pass1(spec)
        cpu['total']=time.process_time_ns()-c; wall['total']=time.perf_counter_ns()-t
    for d in (cpu,wall):d['other']=2*d['total']-sum(d.values())
    return row,cpu,wall


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6]);root=Path('/data')
    toks,off=T.load_source_tokens(root/'train'); ids=np.linspace(0,len(off)-1,256,dtype=np.int64)
    dec=T.SourceDecoder(root/'tokenizer/tokenizer.json')
    codec=T.fit_copy_tokenizer(toks,off,dec,4096,32,5472,slice_toks=1024,max_mb=4); tagger=T.ToolArgsTokenTagger(codec)
    expected=None; blocks=[[],[]]; cpus=[]; critical=[]
    for pair in range(4):
        for arm in (pair%2,1-pair%2):
            with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
                T._FUSED_SETUP_CTX=(toks,off,dec,codec,tagger,ids,tmp)
                t=time.perf_counter()
                with mp.get_context('fork').Pool(4) as pool:
                    rows=pool.map(run_worker,[((i,i*64,(i+1)*64),arm) for i in range(4)])
                blocks[arm].append(time.perf_counter()-t)
                hashes=[]
                for path in sorted(Path(tmp).iterdir()):
                    with path.open('rb') as f:hashes.append((path.name,hashlib.file_digest(f,'sha256').digest()))
                for (i,l,p,s,names),_,_ in rows:hashes.append((i,l.tobytes(),p.tobytes(),s.tobytes(),names))
                if expected is None:expected=hashes
                assert hashes==expected
                if arm:
                    cpu={k:sum(r[1][k] for r in rows) for k in rows[0][1]};cpus.append(cpu)
                    slow=max(rows,key=lambda r:r[2]['total']);critical.append(slow[2])
                    print('pair',pair,'worker CPU ns',json.dumps(cpu),'slowest worker',slow[0][0],'wall ns',json.dumps(slow[2]),flush=True)
    print('wall seconds uninstrumented/instrumented',blocks,'medians',list(map(statistics.median,blocks)),flush=True)
    for name,seq in [('summed CPU',cpus),('slowest worker wall',critical)]:
        print(name,'pooled fractions',{k:round(sum(d[k] for d in seq)/sum(d['total'] for d in seq),4) for k in seq[0]},flush=True)
    print('all products matched; retokenized tokens',sum(int(r[0][1].sum()) for r in rows),flush=True)


if __name__=='__main__':main()
