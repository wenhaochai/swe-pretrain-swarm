"""Two-rank CPU control: asynchronous group waits vs stock with centrally averaged gradients."""
import copy
from datetime import timedelta
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
from torch import distributed as dist, multiprocessing as mp, nn
from torch.nn import functional as F

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here/'job'))
import train as stock
sys.path.insert(0,str(here.parent/'job'))
from inkling_muonh_fast import patch_muonh
from test_muonh import exact


class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(24,8)
        self.layers = nn.ModuleList([nn.Linear(8,12),nn.Linear(12,8)])
        self.lm_head = nn.Linear(8,24,bias=False)

    def loss(self, ids):
        h = self.layers[1](self.layers[0](self.embed(ids)).tanh())
        return F.cross_entropy(self.lm_head(h), (ids+1)%24)


def worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group('gloo',init_method=f'file://{rendezvous}',rank=rank,world_size=2,
                            timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(5608)
        ref = Toy(); model = copy.deepcopy(ref)
        ref_opt = stock.MuonH(ref)
        opt = patch_muonh(SimpleNamespace(**vars(stock)))(model)
        for step in range(4):
            # Include repeated, shared and rank-private rows; the union changes each step.
            batches = [(torch.tensor([1,1,2+r,5+4*r,7+5*r])+step)%24 for r in range(2)]
            union = torch.cat(batches).unique()
            # Independent reference: two backwards at unchanged weights, then average.
            grads = []
            for ids in batches:
                ref.zero_grad(set_to_none=True)
                ref.loss(ids).backward()
                grads.append([p.grad.clone() for p in ref.parameters()])
            for p,a,b in zip(ref.parameters(),*grads,strict=True):
                p.grad = (a+b)*0.5
            ref_stats = ref_opt.step(.01,.004)

            pending = {g:[] for g in ('muon','head','adam')}
            def hook(p, group):
                packed = p is model.embed.weight
                buf = p.grad.index_select(0,union) if packed else p.grad
                work = dist.all_reduce(buf,op=dist.ReduceOp.SUM,async_op=True)
                pending[group].append((work,buf,p if packed else None))

            handles = [p.register_post_accumulate_grad_hook(lambda p,g=g: hook(p,g))
                       for g,ps in [('muon',opt.muon),('head',[opt.head]),('adam',opt.adam_params)] for p in ps]
            model.zero_grad(set_to_none=True)
            model.loss(batches[rank]).backward()
            for h in handles:
                h.remove()
            waits = []
            def wait(group):
                waits.append(group)
                assert pending[group]
                for work,buf,p in pending[group]:
                    work.wait(); buf.mul_(0.5)
                    if p is not None:
                        p.grad.index_copy_(0,union,buf)
                pending[group].clear()
            stats = opt.step(.01,.004,wait)
            assert waits == ['muon','head','adam'] and not any(pending.values())
            exact(stats,ref_stats); exact(model.state_dict(),ref.state_dict()); exact(opt.state_dict(),ref_opt.state_dict())
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(worker,args=(str(Path(tmp)/'rdzv'),),nprocs=2)
    print('2 Gloo ranks, 4 updates: weights, optimizer state, norms and wait order matched stock exactly.')
