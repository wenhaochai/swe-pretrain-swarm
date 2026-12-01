"""python -I bench.py reference_model_dir [cpu|cuda]"""
import sys
from pathlib import Path
import time
import statistics
import torch
sys.path[:0] = [sys.argv[1], str(Path(__file__).resolve().parent)]
import model as ref
from docmeta import build_doc_meta as fast


def make_cu(lens, device):
    return torch.tensor([0,*lens],dtype=torch.int32,device=device).cumsum(0,dtype=torch.int32)


def one(fn,cu,n,device):
    if device=='cuda':torch.cuda.synchronize()
    t=time.perf_counter_ns()
    for i in range(40):fn(cu,n,8192,.1)
    if device=='cuda':torch.cuda.synchronize()
    return (time.perf_counter_ns()-t)/40/1e3


def main(device):
    torch.set_num_threads(1);torch.manual_seed(5454)
    # Includes duplicate bounds (unused empty segments), singleton documents, long docs with a nontrivial scale.
    for lens in ([1],[2],[0,1,0,1,0],[1,1,2,3,4],[32768],[100,0,10000,7]):
        cu=make_cu(lens,device);a,b=[fn(cu,sum(lens),8192,.1) for fn in (ref.build_doc_meta,fast)]
        for v,w in zip(a,b):assert v.dtype==w.dtype and v.shape==w.shape and torch.equal(v,w) and w.is_contiguous()
    cu=make_cu([17,19,1,34,29],device);n=100;x=torch.randn(n,24,device=device);init=torch.randn(4,1,24,device=device)
    def rollout(fn):
        w=init.clone().requires_grad_();losses=[]
        for _ in range(6):
            s,e,scale,*m=fn(cu,n,8,.1);y=ref.static_sconv(x*scale[:,None],w,*m);loss=(y.square()/(e-s)[:,None]).mean();loss.backward();losses.append(loss.item())
            with torch.no_grad():w.add_(w.grad,alpha=-.03);w.grad=None
        return losses,w
    base=rollout(ref.build_doc_meta);alt=rollout(fast);assert base[0]==alt[0] and torch.equal(base[1],alt[1]);print('exact metadata, six SGD losses and end weights matched',flush=True)
    for docs in (1,2,8,128,1024):
        n=32768;cu=make_cu([n//docs]*docs,device);fns=(ref.build_doc_meta,fast);samples=[[],[]]
        for f in fns:one(f,cu,n,device)
        for k in range(10):
            for j in (k%2,(k+1)%2):samples[j].append(one(fns[j],cu,n,device))
        a,b=map(statistics.median,samples);print(f'device={device} docs={docs} median_us ref={a:.2f} expand={b:.2f} ratio={a/b:.3f}',flush=True)


if __name__=='__main__':main(sys.argv[2] if len(sys.argv)>2 else 'cpu')
