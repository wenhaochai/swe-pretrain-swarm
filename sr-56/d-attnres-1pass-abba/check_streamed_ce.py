"""Compare eager streamed adjoints to dense CE, recording the actual scratch storage."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here)); sys.path.insert(0,str(here/'job'))
from pooled_ce import PooledCE, StreamedPooledCE, update_inverse
from train import _ce_chunk


def check(seed,n,v,d,chunk,empty):
    gen=torch.Generator().manual_seed(seed)
    h=torch.randn(n,d,generator=gen).bfloat16().requires_grad_()
    head=(.125*torch.randn(v,d,generator=gen)).requires_grad_()
    target=torch.randint(v,(n,),generator=gen)
    w=torch.randint(4,(n,),generator=gen).float()*.5
    if empty: w.zero_()
    inv=update_inverse(w.sum()); scale=.5
    ref=PooledCE.apply(h,head,target,w,inv,chunk,_ce_chunk)
    gh,gw=torch.autograd.grad(ref*scale,(h,head))
    storage=set()
    def capture(*args):
        buf=args[-1].untyped_storage()
        storage.add((buf.data_ptr(),buf.nbytes()))
        return _ce_chunk(*args)
    s=StreamedPooledCE.apply(h,head,target,w,inv,chunk,capture)
    dh,dw=torch.autograd.grad(s*scale,(h,head))
    assert len(storage)==1 and storage.pop()[1]==min(chunk,n)*v*2
    torch.testing.assert_close(s,ref,rtol=0,atol=0)
    torch.testing.assert_close(dh,gh,rtol=0,atol=0)
    z=(h.detach()@head.detach().bfloat16().T).float().requires_grad_()
    loss=(F.cross_entropy(z,target,reduction='none')*w).sum()*inv
    a=torch.autograd.grad(loss,z)[0].bfloat16()
    expected=sum((a[i:i+chunk].T@h.detach()[i:i+chunk]).float() for i in range(0,n,chunk))*scale
    torch.testing.assert_close(dw,expected,rtol=0,atol=0)
    torch.testing.assert_close(s,loss,atol=1e-6,rtol=1e-6)
    return ((dw-gw).norm()/gw.norm().clamp_min(1e-12)).item()


if __name__=='__main__':
    torch.set_num_threads(1)
    errors=[check(seed,35,128,32,chunk,empty) for seed in (5612,5613,5614) for chunk in (1,8,35,64) for empty in (False,True)]
    print(f'24 comparisons passed; largest head relative L2 vs single GEMM: {max(errors):.8f}')
