"""CPU Gloo: rank-dependent gradients with non-divisible vocabulary and trunk padding."""
import copy
import importlib.util
import os
from pathlib import Path
import tempfile
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

D=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('checkroute',D/'check.py'); c=importlib.util.module_from_spec(spec); spec.loader.exec_module(c)

def worker(rank,world,init):
    torch.set_num_threads(1); dist.init_process_group('gloo',init_method='file://'+init,rank=rank,world_size=world)
    try:
        torch.manual_seed(46268); a=c.Fixture(True); b=copy.deepcopy(a); old=c.load(c.base,'old')(a,world=world,rank=rank,emb_wd=.01); new=c.load(D/'optim_zero1.py','new')(b,world=world,rank=rank,emb_wd=.01)
        # Gloo head interface expects an already reduced dense gradient (as produced by CE).
        head=torch.randn_like(a.lm_head.weight); init_gain=a.norm.clone(); torch.manual_seed(46268+rank)
        for i,lr in enumerate((.001,.004,.002),1):
            for o in (old,new): o.zero_grads()
            for (n,p),(_,q) in zip(a.named_parameters(),b.named_parameters(),strict=True):
                if n=='lm_head.weight':continue
                g=torch.randn_like(p)*(rank+1)
                for v in (p,q):
                    if v.grad is None:v.grad=g.clone()
                    else:v.grad.copy_(g)
            x=old.step(.013,lr,head,[]); y=new.step(.013,lr,head,[])
            assert all(torch.equal(x[k],y[k]) for k in x) and torch.equal(old.adam_flat_buf,new.adam_flat_buf)
            old.sync_fp32_to_model(); new.sync_fp32_to_model()
            for (n,p),(_,q) in zip(a.named_parameters(),b.named_parameters(),strict=True):
                if n!='norm': assert torch.equal(p,q),n
            torch.testing.assert_close(b.norm-init_gain,2*(a.norm-init_gain),atol=4e-7,rtol=0)
            for m in (a,b):
                all_g=[torch.empty_like(m.norm) for _ in range(world)]; dist.all_gather(all_g,m.norm.detach()); assert all(torch.equal(v,m.norm) for v in all_g)
        dist.barrier(); print(f'rank {rank}: 3 paired steps, equal non-gain parameters, synchronized gains verified',flush=True)
    finally:dist.destroy_process_group()

if __name__=='__main__':
    os.environ['GLOO_SOCKET_IFNAME']='lo'
    with tempfile.TemporaryDirectory() as d: mp.start_processes(worker,args=(8,str(Path(d)/'rdzv')),nprocs=8,start_method='fork')
