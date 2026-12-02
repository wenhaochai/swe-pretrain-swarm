"""Two-rank CPU check for a future weighted-loss arm. Does not patch the timed job."""
from datetime import timedelta
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).parent/'job'))
import train as t


def worker(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method='file://'+path,rank=rank,world_size=2,timeout=timedelta(seconds=45))
    try:
        gen=torch.Generator().manual_seed(5610)
        h=torch.randn(2,16,8,generator=gen).bfloat16()
        head=torch.randn(32,8,generator=gen)*0.2
        target=torch.randint(32,(2,16),generator=gen)
        delta=[]
        for mode in ('uniform','mixed','empty_rank','all_empty'):
            weights=torch.ones(2,16); weights[:,-1]=0
            if mode=='mixed':
                weights[0,:12]=1.5; weights[1,:2]=1.5
            if mode=='empty_rank': weights[0].zero_()
            if mode=='all_empty': weights.zero_()
            w=weights[rank]; x=h[rank].clone().requires_grad_()
            total=w.sum(); dist.all_reduce(total); denom=total.clamp_min(1)
            # Rank gradients are averaged; the same inverse must enter both the
            # loss sum and the BF16 logit adjoint before either side-buffer GEMM.
            inv=2/denom; W=head.bfloat16(); g=torch.empty(16,32,dtype=torch.bfloat16)
            loss=torch.zeros(())
            for i in range(0,16,5):
                sl=slice(i,i+5)
                loss+=t._ce_chunk(x.detach()[sl],W,target[rank,sl],w[sl],inv,g[sl])
            loss*=inv; gh=g@W; gw=(g.T@x.detach()).float()
            dist.all_reduce(loss); loss/=2; dist.all_reduce(gw); gw/=2
            # Independent dense global objective, then mirror stock's explicit
            # BF16 rounding in gradient GEMMs (FP32 rank reduction).
            logits=(h@W.T).float().requires_grad_()
            ref=(F.cross_entropy(logits.flatten(0,1),target.flatten(),reduction='none')*weights.flatten()).sum()/denom
            grad=torch.autograd.grad(ref,logits)[0]
            local_g=(2*grad).bfloat16()
            ref_head=torch.stack([(v.T@z).float() for v,z in zip(local_g,h)]).mean(0)
            torch.testing.assert_close(loss,ref,atol=1e-6,rtol=1e-6)
            torch.testing.assert_close(gh,local_g[rank]@W,atol=0,rtol=0)
            torch.testing.assert_close(gw,ref_head,atol=0,rtol=0)
            # Negative control: scaling a stock local mean does not rescale its
            # out-of-autograd head buffer, even though backward sees the factor.
            buf=torch.zeros_like(head)
            naive=t.ChunkedCE.apply(x,head,target[rank],w,5,buf)*(2*w.sum()/denom)
            naive.backward(); dist.all_reduce(buf); buf/=2
            delta.append((buf-ref_head).abs().max().item())
        assert delta[0]==delta[3]==0 and min(delta[1:3])>0,delta
        if rank==0: print('max abs head error, scalar-only control (uniform/mixed/empty-rank/all-empty):',delta,flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker,args=(str(Path(tmp)/'rdzv'),),nprocs=2)
    print('Passed: global loss, local hidden adjoints and averaged head gradients in all four cases.')
