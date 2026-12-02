"""Dense global objective vs pooled CE, including microbatch accumulation and loss scaling."""
from datetime import timedelta
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from pooled_ce import PooledCE, update_inverse
sys.path.insert(0,str(here/'job'))
import train as t


def worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2,timeout=timedelta(seconds=45))
    try:
        gen=torch.Generator().manual_seed(5611)
        hidden=torch.randn(2,3,9,8,generator=gen).bfloat16()
        init=torch.randn(24,8,generator=gen)*.2
        targets=torch.randint(24,(2,3,9),generator=gen)
        for mode in ('mixed','empty_rank','fractional','empty_update'):
            weights=torch.ones_like(targets,dtype=torch.float32); weights[:,:,-1]=0.
            weights[0,0]=0.; weights[1,1,:7]=1.5
            if mode=='empty_rank': weights[0]=0.
            if mode in ('fractional','empty_update'):
                weights.zero_()
                if mode=='fractional': weights[0,1,2]=.25
            inv=update_inverse(weights[rank].sum())
            head=init.clone().requires_grad_(); xs=[]; loss=torch.zeros(())
            # Shared FP32 trunk bias tests accumulation upstream of the hidden adjoints.
            bias=torch.zeros(8,requires_grad=True)
            for m in range(3):
                x=(hidden[rank,m].float()+bias).bfloat16(); x.retain_grad(); xs.append(x)
                v=PooledCE.apply(x,head,targets[rank,m],weights[rank,m],inv,4,t._ce_chunk)
                (v*.5).backward(); loss+=v.detach()
            dist.all_reduce(loss); loss/=2
            dist.all_reduce(head.grad); head.grad/=2
            W=init.bfloat16(); z=(hidden@W.T).float().requires_grad_()
            ce=F.cross_entropy(z.reshape(-1,24),targets.flatten(),reduction='none').reshape_as(weights)
            mass=weights.sum(); ref=(ce*weights).sum()/torch.where(mass>0,mass,1.)
            adj=(2*torch.autograd.grad(ref,z)[0]).bfloat16()
            expected=torch.stack([sum((a.T@h).float()*.5 for a,h in zip(grads,hs)) for grads,hs in zip(adj,hidden)]).mean(0)
            torch.testing.assert_close(loss,ref,atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(head.grad,expected,rtol=0,atol=0)
            dist.all_reduce(bias.grad); bias.grad/=2
            expected_bias=torch.stack([sum(((a@W)*.5).float().sum(0) for a in grads) for grads in adj]).mean(0)
            torch.testing.assert_close(bias.grad,expected_bias,rtol=0,atol=0)
            for m,x in enumerate(xs):
                torch.testing.assert_close(x.grad,(adj[rank,m]@W)*.5,rtol=0,atol=0)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker,args=(str(Path(tmp)/'rdzv'),),nprocs=2)
    print('Passed 4 pooled objectives on 2 ranks x 3 microbatches: losses, accumulated head and hidden gradients.')
