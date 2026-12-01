"""Fresh train-only fitted pieces, real role labels, actual StageLoader CPU ring."""
import hashlib
import importlib.util
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np
import torch

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here/'recipe'),'/task']
import train as alt
from ring_targets import fill_targets


def check_targets(parent):
    rng=np.random.default_rng(5465)
    for b in (1,2,5):
        for t in (1,2,17,4096,32768):
            ids=rng.integers(0,32,size=(b,t)); ids[:,0]=3; ids[:,-1]=3
            cats=rng.integers(0,10,size=(b,t),dtype=np.uint8); eligible=rng.integers(0,2,size=(b,t),dtype=np.uint8).astype(bool)
            for eos in (3,35):
                expected=parent.build_dense_targets(ids,cats,eligible,eos)
                out=[np.empty_like(x) for x in expected]; fill_targets(ids,cats,eligible,eos,*out)
                assert all(np.array_equal(x,y) and x.dtype==y.dtype for x,y in zip(out,expected))
    times=[[],[]]; b,t=2,32768; ids=ids[:b];cats=cats[:b];eligible=eligible[:b]
    outs=[np.empty((b*t,),dtype=dt) for dt in (np.int64,np.uint8,bool)]
    for i in range(10):
        for arm in (i%2,1-i%2):
            tick=time.perf_counter()
            for _ in range(64):
                if arm: fill_targets(ids,cats,eligible,3,*outs)
                else:
                    values=parent.build_dense_targets(ids,cats,eligible,3)
                    for dst,src in zip(outs,values): np.copyto(dst,src)
            times[arm].append((time.perf_counter()-tick)/64)
    print('target+slot median us',*[statistics.median(v)*1e6 for v in times],flush=True)


def rank_run(m,toks,cats,offsets,hashes,bos,eos,t,rank,verify):
    def pack(t,epoch):
        return m.pack_epoch_sharded_bins(offsets,t,np.zeros(len(offsets),np.int32),1,None,hashes,True,128,epoch,[2048,-1]*6)
    loader=m.StageLoader(toks,cats,t,16,rank,8,5465,bos,eos,64,{},pack,autostart=False)
    cpu=torch.device('cpu'); h=hashlib.sha256(); n=128
    start=time.perf_counter();loader.start()
    try:
        for _ in range(n):
            batch=loader.next(cpu)
            if verify:
                for x in batch:
                    if torch.is_tensor(x): h.update(memoryview(x.numpy()).cast('B'))
                    else: h.update(int(x).to_bytes(8,'little'))
        dt=time.perf_counter()-start
    finally:loader.stop()
    assert loader._cur_ep>=1
    return dt,h.digest()


def main(parent):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6]); torch.set_num_threads(1)
    spec=importlib.util.spec_from_file_location('orig_train',parent/'train.py');base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    check_targets(base)
    root=Path('/data'); src,offs=alt.load_source_tokens(root/'train'); idx=np.linspace(0,len(offs)-1,128,dtype=np.int64)
    dec=alt.SourceDecoder(root/'tokenizer/tokenizer.json'); tok=alt.fit_copy_tokenizer(src,offs,dec,4096,32,5465,slice_toks=1024,max_mb=4)
    with tempfile.TemporaryDirectory() as tmp:
        alt._FUSED_SETUP_CTX=(src,offs,dec,tok,alt.ToolArgsTokenTagger(tok),idx,tmp)
        _,lens,_,hashes,_=alt._fused_worker_pass1((0,0,len(idx)))
        ends=lens.cumsum();offsets=np.stack([ends-lens,ends],axis=1)
        toks=np.memmap(Path(tmp)/'tok_0.u16',np.uint16,'r'); cats=np.memmap(Path(tmp)/'cat_0.u8',np.uint8,'r')
        for t in (16384,32768):
            args=(toks,cats,offsets,hashes,tok.bos_id,tok.eos_id,t)
            for r in (0,7):
                assert rank_run(base,*args,r,True)[1]==rank_run(alt,*args,r,True)[1]
            times=[[],[]]
            for i in range(8):
                for j in (i%2,1-i%2):times[j].append(rank_run((base,alt)[j],*args,i,False)[0])
            print('T',t,'128 batches; median batch/s',*[128/statistics.median(x) for x in times],
                  'paired ratio',statistics.median(x/y for x,y in zip(*times)),
                  'wins',sum(x>y for x,y in zip(*times)),flush=True)
    print('exact worker payloads on two rank slices at each context; fixture tokens',sum(lens),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
