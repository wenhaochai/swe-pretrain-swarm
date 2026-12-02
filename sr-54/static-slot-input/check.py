"""Real train-only bins, two static producer implementations, same unpaced consumer."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'recipe'))
import train as alt
spec=importlib.util.spec_from_file_location('parent_train', HERE.parent/'static-scan-replay/recipe/train.py')
base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)


def check_rows():
    ids=np.arange(6000,dtype=np.uint16); cats=np.full(6000,7,np.uint8)
    n=0
    for t in (1,17,4096):
        for length in (0,1,t//2,t):
            for sf in (0,1,7,length,length+1):
                for prefix in (0,4,sf,sf+3):
                    for damp in (True,False):
                        for sid in (-1,1):
                            segs=[(sid,5,5+length,sf)]
                            expected=base.assemble_and_tag_bin_fast(ids,cats,segs,t,0,1,damp,prefix)
                            out=[np.full_like(x, True if x.dtype==bool else 55) for x in expected]
                            alt.assemble_into(ids,cats,segs,*out,0,1,damp,prefix)
                            assert all(a.tobytes()==b.tobytes() for a,b in zip(expected,out)); n+=1
    return n


def drain(m,assets,t,rank,verify):
    toks,cats,offs,hashes,bos,eos=assets
    def pack(t,ep):return m.pack_epoch_sharded_bins(offs,t,np.zeros(len(offs),np.int32),1,None,hashes,True,128,ep,[2048,-1]*6)
    ld=m.StageLoader(toks,cats,t,16,rank,8,5465,bos,eos,64,{},pack,autostart=False)
    cpu=torch.device('cpu'); digest=hashlib.sha256(); get=ld.q.get; wait=0.
    def timed_get(*args,**kwargs):
        nonlocal wait
        before=time.perf_counter(); x=get(*args,**kwargs); wait+=time.perf_counter()-before; return x
    ld.q.get=timed_get
    start=time.perf_counter(); proc=time.process_time()
    try:
        ld.start()
        for _ in range(48):
            batch=ld.next(cpu)
            if verify:
                assert len(batch)==8
                for x in batch:
                    if torch.is_tensor(x):
                        y=x.numpy(); digest.update(repr((y.dtype.str,y.shape)).encode()); digest.update(memoryview(y).cast('B'))
                    else:digest.update(int(x).to_bytes(8,'little'))
        times=[time.perf_counter()-start,time.process_time()-proc,wait]
        assert ld._cur_ep>0
    finally:ld.stop()
    return digest.digest(),times


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
    cases=check_rows(); src,offs=alt.load_source_tokens(Path('/data/train')); idx=np.linspace(0,len(offs)-1,96,dtype=np.int64)
    dec=alt.SourceDecoder(Path('/data/tokenizer/tokenizer.json')); tok=alt.fit_copy_tokenizer(src,offs,dec,4096,32,5465,slice_toks=1024,max_mb=4)
    with tempfile.TemporaryDirectory() as tmp:
        alt._FUSED_SETUP_CTX=(src,offs,dec,tok,alt.ToolArgsTokenTagger(tok),idx,tmp)
        _,lens,_,hashes,_=alt._fused_worker_pass1((0,0,len(idx))); ends=lens.cumsum(); offsets=np.stack((ends-lens,ends),axis=1)
        toks=np.memmap(Path(tmp)/'tok_0.u16',np.uint16,'r'); cats=np.memmap(Path(tmp)/'cat_0.u8',np.uint8,'r')
        assert len(toks)==len(cats)==ends[-1] and np.any(cats==7); assets=(toks,cats,offsets,hashes,tok.bos_id,tok.eos_id)
        for t in (16384,32768):
            for rank in (0,7):assert drain(base,assets,t,rank,True)[0]==drain(alt,assets,t,rank,True)[0]
            pairs=[]
            for k in range(6):
                row=[None,None]; rank=(0,7,7,0,0,7)[k]
                for j in (k%2,1-k%2):row[j]=drain((base,alt)[j],assets,t,rank,False)[1]
                pairs.append(row)
            print(json.dumps(dict(t=t,docs=len(idx),positions=len(toks),row_cases=cases,matched_batches=96,pairs=pairs)),flush=True)


if __name__=='__main__': main()
