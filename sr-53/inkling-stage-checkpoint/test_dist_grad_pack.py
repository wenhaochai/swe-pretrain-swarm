"""Check whole sharded optimizer updates after substituting only the tested pack loop."""
import argparse
import copy
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType

import torch
import torch.distributed as dist


def worker(rank, source, store):
    sys.path[:0]=[str(source),str(Path(__file__).resolve().parent)]
    import optim_zero1 as oz
    from emit_selective_pack import render
    patched=ModuleType('selective_optim_zero1');exec(compile(render((source/'optim_zero1.py').read_bytes()),'<selective-optimizer>','exec'),patched.__dict__)
    torch.set_num_threads(1);os.environ['NANOTB_CPU_BF16_TEST']='1'
    dist.init_process_group('gloo',init_method='file://'+store,rank=rank,world_size=2)
    try:
        torch.manual_seed(53)
        net=torch.nn.Module();net.embed=torch.nn.Embedding(16,4);net.lm_head=torch.nn.Linear(4,16,bias=False)
        net.layers=torch.nn.ModuleList([torch.nn.Linear(4,8),torch.nn.Linear(8,4),torch.nn.Linear(4,8)])
        models=[net,copy.deepcopy(net)];opts=[mod.ShardedInklingMuonH(m,rank,2) for m,mod in zip(models,(oz,patched))]
        assert all(any(o.has_padding.values()) for o in opts)
        for step in range(4):
            for opt in opts:
                torch.manual_seed(170+step*2+rank);opt.zero_grads()
                for j,p in enumerate(opt.muon_params):
                    if (step+rank+j)%3: p.grad=torch.randn_like(p)
                for p in opt.adam_params:p.grad.copy_(torch.randn_like(p))
                for buf in opt.g_tot_buf.values():buf.fill_(float('nan'))
                head=torch.randn_like(opt.head);dist.all_reduce(head);head/=2
                stats=opt.step(.01,.001,head,[]);opt.last_stats=stats
            a,b=opts
            checks=[(x,y) for x,y in zip(models[0].parameters(),models[1].parameters())]
            for attr in ('P_sh','buf_sh','v_bufs','g_tot_buf','g_sh_buf','last_stats'):
                x,y=getattr(a,attr),getattr(b,attr);checks.extend((x[k],y[k]) for k in x)
            checks.extend((getattr(a,k),getattr(b,k)) for k in ('head_sh','h_mu_sh','h_nu_sh','adam_flat_buf'))
            for p,q in zip(a.adam_params,b.adam_params):checks.extend((x,b.adam.state[q][k]) for k,x in a.adam.state[p].items())
            assert all(torch.equal(x,y) and torch.isfinite(x).all() for x,y in checks)
        dist.barrier()
        if rank==0:print(f'PASS: two Gloo ranks, four updates, {len(checks)} finite tensor comparisons per rank on final update')
    finally:dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);a=p.parse_args()
    with tempfile.TemporaryDirectory() as d:torch.multiprocessing.spawn(worker,args=(a.source.resolve(),str(Path(d)/'store')),nprocs=2)
