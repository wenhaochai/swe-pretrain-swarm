"""Gloo empty-rank fit, dense FP64 checks, and CPU BF16 readout rounding."""
from pathlib import Path
import os,sys,tempfile
import torch
import torch.distributed as dist
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import train as T


def run(rank,path):
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2)
    try:
        gen=torch.Generator().manual_seed(5254); n,v=400,32
        h=torch.randn(n,32,generator=gen); w=torch.randn(v,32,generator=gen)/6
        z=F.linear(h,w); lengths=torch.arange(v)%7
        f=lengths.double().log1p(); f=(f-f.mean())/f.std(unbiased=False)
        y=torch.multinomial((z*.85-.4*f).softmax(1),1,generator=gen).flatten()
        def fit(scale,rows=400,bad=False):
            obj=T.LengthCal(lengths,'cpu',scale)
            if rank==0:
                obj.docs+=4
                for chunk in torch.arange(rows).split(96):
                    zz=z[chunk].clone()
                    if bad: zz[0,0]=float('nan')
                    obj.add(zz,None,y[chunk])
            return obj.finish(True)
        scale=fit(None); oracle=min(T.ID_GRID,key=lambda s:float(F.cross_entropy(z.double()*s,y)))
        assert scale==oracle; slope=fit(scale); lo,hi=-1.,1.
        for _ in range(28):
            mid=(lo+hi)/2
            if (((z.double()*scale+mid*f).softmax(1)*f).sum(1)-f[y]).mean()>0: hi=mid
            else: lo=mid
        assert abs(slope-(lo+hi)/2)<1e-6
        assert fit(None,32) is None and fit(None,bad=True) is None and fit(scale,bad=True) is None
        actual=F.linear(h.bfloat16(),(w*scale).bfloat16(),(slope*f).bfloat16()).float()
        expected=F.linear(h.bfloat16(),w.bfloat16()).double()*scale+slope*f
        err=(actual-expected).abs().max().item(); assert err<.04,err
        if rank==0: print(f'GLOO PASS empty_rank=1 scale={scale} slope={slope:.8f} bf16_max_abs={err:.6f}',flush=True)
    finally: dist.destroy_process_group()

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.start_processes(run,args=(os.path.join(tmp,'init'),),nprocs=2,start_method='fork')
