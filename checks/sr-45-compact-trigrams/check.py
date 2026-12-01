"""Measure exact retrieval outputs, CPU extraction time, and separately traced Python peaks."""
import argparse
import gc
from importlib.util import spec_from_file_location,module_from_spec
import json
from pathlib import Path
import sys
import time
import tracemalloc

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-copy-depth'))
from long_sessions import SourceDecoder,fit_copy_tokenizer,new as parent,bpb
spec=spec_from_file_location('compact',HERE.parents[1]/'sr-45/compact-trigrams/rendercopy.py');compact=module_from_spec(spec);spec.loader.exec_module(compact)
MODS=(parent,compact)


def exact(a,b):
    assert len(a)==len(b) and all(u.shape==v.shape and u.dtype==v.dtype and u.tobytes()==v.tobytes() for u,v in zip(a,b))


def synthetic(tok):
    x=tok.encode('<tool_response>2\tline\n2\tline\n</tool_response><tool_call>'+('"line":2,'*40)+'</tool_call>');full=compact.candidates(x,tok);exact(full,parent.candidates(x,tok));assert len(full[0])>30
    for i in range(1,len(x)+1):exact(compact.candidates(x[:i],tok),[v[full[0]<i] for v in full])
    twice=compact.candidates(x+[tok.eos_id]+x,tok);ix=twice[0]>len(x);exact((twice[0][ix]-len(x)-1,twice[1][ix],twice[2][ix]),full)
    return len(x)


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',type=Path,required=True);args=ap.parse_args()
    ref=json.loads((HERE.parent/'sr-45-copy-depth/long_sessions.json').read_text());src=Path('/data');off=np.load(src/'train/offsets.npy');t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r');dec=SourceDecoder(str(src/'tokenizer/tokenizer.json'));lengths=off[:,1]-off[:,0];pool=np.flatnonzero((lengths>=32768)&(lengths<=65536));assert len(pool)==ref['pool_size']
    tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=991,exclude_src_set=set(pool),slice_toks=2048);sy=synthetic(tok);times=[];peaks=[];firsts=[];rows=0
    for doc in ref['docs']:
        txt=dec.decode_body(t,*map(int,off[doc['source_id']]))[0];ids=tok.encode(txt);assert len(ids)==doc['model_length']
        for lo,hi,_,pre in bpb.plan(len(ids),32767,tok.bos_id,ids[0]):
            x=np.array(([tok.bos_id] if pre else [])+ids[lo:hi]);elapsed=[0.,0.];results=[None,None]
            if not times:
                for mod in MODS:mod.candidates(x,tok)
            if lo==0:firsts.append(x)
            for j in (0,1) if len(times)%2==0 else (1,0):
                gc.collect();start=time.perf_counter();results[j]=MODS[j].candidates(x,tok);elapsed[j]=time.perf_counter()-start
            exact(*results);times.append(elapsed);rows+=len(results[0][0]);del results
    print('exact windows',len(times),'rows',rows,'pooled seconds',np.sum(times,0),flush=True)
    for i,x in enumerate(firsts):
        peak=[0,0]
        for j in (0,1) if i%2==0 else (1,0):
            gc.collect();tracemalloc.start();a=MODS[j].candidates(x,tok);peak[j]=tracemalloc.get_traced_memory()[1];tracemalloc.stop();del a
        peaks.append(peak);print('traced',i+1,peak,flush=True)
    out=dict(prefix_cuts=sy,eos_isolation=True,exact_windows=len(times),candidate_rows=rows,seconds=np.sum(times,0).tolist(),median_traced_bytes=np.median(peaks,0).tolist(),window_seconds=times,first_window_traced_bytes=peaks)
    with args.report.open('x') as f:json.dump(out,f,indent=2);f.write('\n')


if __name__=='__main__':main()
