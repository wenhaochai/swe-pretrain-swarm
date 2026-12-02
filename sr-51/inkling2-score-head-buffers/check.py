"""Private scorer-loader parity and isolated synthetic CPU allocator/timing microbenchmark."""
import argparse
import json
from pathlib import Path
import resource
import statistics
import subprocess
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'inkling2-unloop24-args8-60m'/'recipe'
sys.path.insert(0,'/task')
from nanotb.score import load_model


def equal(x,y):
    assert x.shape==y.shape and x.dtype==y.dtype==torch.float32 and torch.isfinite(x).all() and torch.equal(x,y)


def parity(checkpoint):
    parent,candidate=[load_model(str(recipe),str(checkpoint),'cpu') for recipe in (PARENT,HERE/'recipe')]
    gen=torch.Generator().manual_seed(393); tested=[]
    for b,t in ((1,1),(1,19),(2,128),(3,343)):
        ids=torch.randint(parent.model.c['vocab'],(b,t),generator=gen); ids[:,t//2]=parent.eos_id
        ref=parent.logits(ids); out=candidate.logits(ids); equal(ref,out); equal(out,candidate.logits(ids))
        # The parent may use a different GEMM shape on the prefix. Compare vs the parent's prefix itself.
        prefix=ids[:,:max(1,t//2)]; equal(parent.logits(prefix),candidate.logits(prefix))
        alt=ids.clone(); alt[:,t//2+1:]=3; equal(out[:,:t//2+1],candidate.logits(alt)[:,:t//2+1])
        tested.append([b,t])
    return tested


@torch.inference_mode()
def kernel(mode,raw,bias,dst):
    if mode=='parent': dst.copy_(23.0*torch.sigmoid((raw.float()+5.0)/7.5)+bias)
    else: dst.copy_(raw); dst.add_(5.0).div_(7.5).sigmoid_().mul_(23.0).add_(bias)


def micro(mode):
    # Separate single-thread processes: same input/output touched BEFORE RSS baseline.
    torch.set_num_threads(1); gen=torch.Generator().manual_seed(443)
    raw=torch.randn(1024,32768,dtype=torch.bfloat16,generator=gen); bias=torch.randn(32768,generator=gen)
    dst=torch.zeros(raw.shape,dtype=torch.float32); prior=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    times=[]
    for i in range(4):
        t=time.perf_counter();kernel(mode,raw,bias,dst); times.append(time.perf_counter()-t)
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(seconds=times,median_warm_seconds=statistics.median(times[1:]),peak_increment_kib=rss-prior,
                         digest=__import__('hashlib').sha256(memoryview(dst.numpy()).cast('B')).hexdigest())))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--micro',choices=('parent','candidate'));ap.add_argument('--checkpoint',type=Path);ap.add_argument('--out',type=Path);a=ap.parse_args()
    if a.micro: micro(a.micro)
    else:
        assert a.checkpoint and a.out and not a.out.exists();torch.set_num_threads(1);shapes=parity(a.checkpoint)
        results={k:[] for k in ('parent','candidate')}
        for k in ('parent','candidate','candidate','parent'):
            results[k].append(json.loads(subprocess.check_output([sys.executable,'-IB',__file__,'--micro',k])))
        assert len({v['digest'] for vs in results.values() for v in vs})==1
        r=dict(shapes=shapes,fp32_scorer_bit_exact=True,bf16_raw_micro_bit_exact=True,micro_shape=[1024,32768],
               cpu_only=True,torch_version=str(torch.__version__),measurements=results)
        with a.out.open('x') as f:json.dump(r,f,indent=2); f.write('\n')
        print(json.dumps(r))
