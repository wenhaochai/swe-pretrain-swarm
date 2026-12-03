"""Check the CPU CE fallback on uneven ranks against one FP64 global objective."""
import json
import os
from pathlib import Path
import sys
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'sr-50/inkling18-fourier-gains-off'))
from cuda_kernels import DenseBF16CEWorkspace, FusedDenseBF16CE


def run():
    torch.set_num_threads(1)
    dist.init_process_group('gloo')
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 2
    gen = torch.Generator().manual_seed(3591)
    x = torch.randn(12, 8, generator=gen)
    W = torch.randn(17, 8, generator=gen) / 4
    b = torch.randn(17, generator=gen) / 4
    t = torch.arange(12)
    conj = (t + 1) % 17
    conj[::3] = -1
    conj[1::4] = t[1::4]
    mask = (t % 4 == 0).float()
    cases = []
    for weights in ([0] * 6 + [.28, 1, 1, .28, 0, .28], [0] * 12, [.01] * 12):
        w = torch.tensor(weights, dtype=torch.float)
        q = slice(rank * 6, (rank + 1) * 6)
        h = x[q].detach().requires_grad_(); bias = b.clone().requires_grad_()
        den = w[q].sum(); work = dist.all_reduce(den, op=dist.ReduceOp.AVG, async_op=True)
        ws = DenseBF16CEWorkspace(4, 17, 8, torch.device('cpu'), world=world)
        pending, stats = [], [None, None]
        loss = FusedDenseBF16CE.apply(h, W, t[q], w[q], mask[q], den, work, 1., ws, None, pending, stats, conj[q], .1, True, bias)
        loss.backward()
        for op in pending: op.wait()
        avg_loss = loss.detach().clone(); dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
        dist.all_reduce(bias.grad, op=dist.ReduceOp.AVG)
        xr, Wr, br = [v.double().requires_grad_() for v in (x, W, b)]
        lp = F.linear(xr, Wr, br).log_softmax(-1); raw = -lp[t, t]
        alt = -lp[t, conj.clamp_min(0)]
        ce = torch.where((conj >= 0) & (conj != t), .9 * raw + .1 * alt, raw)
        # Production clamps the rank-mean weight sum to 1, so the
        # equivalent global denominator floor is world, not 1.
        ref = (ce * w).sum() / w.double().sum().clamp_min(world); ref.backward()
        errors = {k: float((actual.detach() - expected.detach()).abs().max()) for k, actual, expected in [
            ('loss', avg_loss, ref), ('head', ws.gW_fp32, Wr.grad), ('bias', bias.grad, br.grad),
            ('hidden', h.grad / world, xr.grad[q]), ('argument_nll_sum', stats[0], (raw[q] * mask[q]).sum()), ('arg_count', stats[1], mask[q].sum()),
        ]}
        keys = sorted(errors); mx = torch.tensor([errors[k] for k in keys], dtype=torch.float64); dist.all_reduce(mx, op=dist.ReduceOp.MAX)
        assert mx.max().item() < 2e-6, (rank, errors)
        cases.append(dict(rank_weight_sums=w.view(world,-1).sum(1).tolist(), max_abs=dict(zip(keys, mx.tolist()))))
    if rank == 0:
        print(json.dumps(dict(backend='cpu/gloo', ranks=world, chunk=4, rows_per_rank=6, vocab=17, hidden=8, cases=cases), indent=2))
    dist.destroy_process_group()


if __name__ == '__main__': run()
