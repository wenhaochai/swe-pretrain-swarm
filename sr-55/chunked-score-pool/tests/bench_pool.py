"""Isolated CPU BF16 pooling microbenchmark; subprocess per measurement, no weights or data stored."""
import hashlib
import json
import os
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time


def worker(mode, seed):
    os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import model as M
    import torch
    torch.set_num_threads(1); torch.manual_seed(seed); n,d=32768,1024
    x=torch.randn(n,d,dtype=torch.bfloat16); w=torch.randn(4,d).softmax(dim=0).bfloat16()
    pos=torch.arange(n); first=torch.where(pos%4093==0,pos,0).cummax(0).values
    ix=pos[((pos-first)%4==0) | ((pos%873)<98)]; real=len(ix); ix=torch.nn.functional.pad(ix,(0,n-real),value=n-1)
    def old():
        span=ix[:,None]-torch.arange(4)[None,:]; weights=(span>=first[ix,None]).unsqueeze(-1).to(x.dtype)*w
        return (x[span.clamp_min(0)]*weights).sum(1)/weights.sum(1).clamp_min(1e-5)
    high=lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    with torch.inference_mode():
        before=high(); t=time.perf_counter(); out=old() if mode=='baseline' else M._pool_rows(x,first,ix,w,chunk=2048,real=real if mode=='reuse' else None); elapsed=time.perf_counter()-t; peak=high()
        digest=hashlib.sha256(memoryview(out.view(torch.uint16).numpy()).cast('B')).hexdigest()
    print(json.dumps(dict(mode=mode,seed=seed,real=real,seconds=elapsed,before_kib=before,peak_kib=peak,delta_kib=peak-before,digest=digest)))


if __name__=='__main__':
    if len(sys.argv)>1: worker(sys.argv[1],int(sys.argv[2]))
    else:
        records=[]
        for seed in (55,56,57,58):
            order=['baseline','chunk','reuse'] if seed%2 else ['reuse','chunk','baseline']; paired=[]
            for mode in order:
                r=json.loads(subprocess.check_output([sys.executable,'-I','-B',__file__,mode,str(seed)],text=True));paired.append(r);records.append(r);print(json.dumps(r),flush=True)
            assert len({r['digest'] for r in paired}) == 1
        for mode in ('baseline','chunk','reuse'):
            rr=[r for r in records if r['mode']==mode];print(json.dumps(dict(mode=mode,median_cpu_seconds=statistics.median(r['seconds'] for r in rr),median_peak_increase_mib=statistics.median(r['delta_kib'] for r in rr)/1024)),flush=True)
