"""CPU-only comparisons on synthetic buffers; no train/dev data or GPU required."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/'recipe'))
import train


def reference():
    tree = ast.parse(subprocess.check_output(['git','-C',str(HERE),'show',
        'e55a1cf9:sr-53/macro-static-trunk/recipe/model.py'], text=True))
    tree.body = [n for n in tree.body if getattr(n,'name',None)=='doc_boundaries_and_pos_np']
    ns = dict(np=np, EOS_ID=train.M.EOS_ID)
    exec(compile(tree,'static_parent','exec'),ns)
    return ns['doc_boundaries_and_pos_np']


def equal(a,b):
    assert a[1]==b[1]
    for j in (0,2,3):
        assert a[j].shape==b[j].shape and a[j].dtype==b[j].dtype and a[j].tobytes()==b[j].tobytes()


def loader(fn,t,rank,verify):
    rng=np.random.default_rng(1625); lengths=rng.integers(t//8,4*t,257)
    hi=lengths.cumsum(); offs=np.column_stack((hi-lengths,hi)); hashes=rng.bit_generator.random_raw(len(hi))
    toks=rng.integers(2,4096,int(hi[-1]),dtype=np.uint16); cats=rng.integers(0,10,len(toks),dtype=np.uint8)
    toks[hi-1]=1; toks[::2051]=1; shards=rng.integers(0,4,len(hi))
    def pack(t,ep):
        return train.pack_epoch_sharded_bins(offs,t,shards,4,None,hashes,True,128,ep,[1024,-1])
    train.M.doc_boundaries_and_pos_np=fn
    ld=train.StageLoader(toks,cats,t,16,rank,8,27,0,1,64,{},pack,autostart=False)
    h=hashlib.sha256(); wall=time.perf_counter(); cpu=time.process_time()
    try:
        ld.start()
        for _ in range(48):
            item=ld.next(torch.device('cpu'))
            if verify:
                assert len(item)==8
                for field in item:
                    if isinstance(field,torch.Tensor):
                        arr=field.numpy(); h.update(repr((arr.shape,arr.dtype.str)).encode()); h.update(arr.tobytes())
                    else: h.update(str(int(field)).encode()+b';')
        elapsed=[time.perf_counter()-wall,time.process_time()-cpu]
        assert ld._cur_ep>0
    finally: ld.stop()
    return h.hexdigest(),elapsed


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
    funcs=(reference(),train.M.doc_boundaries_and_pos_np); rng=np.random.default_rng(935)
    for b,t in [(0,4),(2,0),(1,1),(7,39),(2,16384),(2,32768)]:
        for every in (1,2,31,2048,None):
            x=np.zeros((b,t*2),dtype=np.int32)[:,::2]
            if every: x[:,::every]=1
            equal(*(f(x,1) for f in funcs))
    for t in (16384,32768):
        x=rng.integers(2,4096,(2,t)); x[:,::2048]=1
        rows=[]
        for k in range(6):
            row=[None,None]
            for j in (k%2,1-k%2):
                start=time.perf_counter(); cpu=time.process_time()
                for _ in range(64): funcs[j](x,1)
                row[j]=[(time.perf_counter()-start)/64,(time.process_time()-cpu)/64]
            rows.append(row)
        print(json.dumps(dict(kind='boundary',t=t,seconds=rows)),flush=True)
        for rank in (0,7):
            assert loader(funcs[0],t,rank,True)[0]==loader(funcs[1],t,rank,True)[0]
        rows=[]
        for k in range(6):
            row=[None,None]; rank=(0,7,7,0,0,7)[k]
            for j in (k%2,1-k%2): row[j]=loader(funcs[j],t,rank,False)[1]
            rows.append(row)
        print(json.dumps(dict(kind='loader48',t=t,seconds=rows,matched_batches_per_arm=96)),flush=True)


if __name__=='__main__': main()
