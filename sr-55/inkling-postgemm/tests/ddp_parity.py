"""Eight-rank Gloo: switch SAC policies across real DDP backward/AdamW updates."""
import argparse
import importlib.util
import json
from datetime import timedelta
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts


class Loss(torch.nn.Module):
    def __init__(self, trunk):
        super().__init__(); self.trunk = trunk

    def forward(self, ids, cu, mx, tgt):
        h = self.trunk.hidden(ids.flatten(), cu, mx)
        return torch.nn.functional.cross_entropy(self.trunk.lm_head(h), tgt)


def worker(rank, source, url):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=url, world_size=8, rank=rank, timeout=timedelta(seconds=60))
    try:
        spec = importlib.util.spec_from_file_location('model', source/'model.py')
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        cfg = dict(hidden=32, inter=96, heads=4, kv_heads=1, head_dim=8, d_rel=4, rel_extent=16,
                   sliding_window_size=16, loop_num_passes=1, vocab=128, loop_gate_rank=8, eos_id=127)
        torch.manual_seed(551)
        a,b = [m.Inkling2Mini(cfg) for _ in range(2)]
        a.init_weights(551); b.load_state_dict(a.state_dict())
        models = [DDP(Loss(x),find_unused_parameters=True) for x in (a,b)]
        opts = [torch.optim.AdamW(x.parameters(),lr=.001) for x in models]
        rng = torch.Generator().manual_seed(551+rank)
        for step, arm in enumerate(('down','all','split')):
            ids = torch.randint(0,126,(1,32),generator=rng); ids[0,4+rank] = 127
            tgt = torch.randint(0,126,(32,),generator=rng)
            cu,mx = m.doc_boundaries(ids,127); losses = []
            for model,opt,policy in zip(models,opts,('split',arm)):
                def select(ctx, op, *inputs, **kw):
                    if op == torch.ops.aten.mm.default and (policy == 'all' or inputs[1].shape[0] > inputs[1].shape[1]):
                        return CheckpointPolicy.MUST_SAVE
                    return CheckpointPolicy.PREFER_RECOMPUTE
                def dispatch(fn,*args,**kw):
                    if policy != 'split' and fn is m._block_post:
                        kw['context_fn'] = lambda: create_selective_checkpoint_contexts(select)
                    return checkpoint(fn,*args,**kw)
                m.grad_ckpt = dispatch
                opt.zero_grad(set_to_none=True); loss = model(ids,cu,mx,tgt); loss.backward(); opt.step()
                losses.append(loss.detach())
            deltas = [abs(losses[0]-losses[1]), torch.tensor(0.),torch.tensor(0.)]
            for p,q in zip(a.parameters(),b.parameters()):
                assert (p.grad is None) == (q.grad is None)
                if p.grad is not None:
                    deltas[1] = torch.maximum(deltas[1], (p.grad-q.grad).abs().max())
                deltas[2] = torch.maximum(deltas[2], (p.detach()-q.detach()).abs().max())
            maxima = torch.stack(deltas); dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(json.dumps(dict(step=step,policy=arm,all_rank_max_deltas=maxima.tolist())),flush=True)
            assert torch.equal(maxima,torch.zeros_like(maxima))
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('source',type=Path); args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(worker,args=(args.source,'file://'+tmp+'/store'),nprocs=8,start_method='fork')
