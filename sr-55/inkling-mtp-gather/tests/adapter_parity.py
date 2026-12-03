"""Synthetic CPU interpreter parity through the reference's two MTP heads and AdamW."""
import copy
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from torch.nn import functional as F
from train import ToolCallMTPAdapter
from mtp_gather import gather
import cuda_kernels as CK
import lexical


def same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert torch.equal(a.detach().reshape(-1).contiguous().view(torch.uint8),
                       b.detach().reshape(-1).contiguous().view(torch.uint8))


def check(dtype, reference_ce=False):
    torch.manual_seed(55)
    n, d, v = 61, 32, 53
    w = torch.randn(v, d).requires_grad_()
    projection = torch.randn(v, d).to(dtype)
    rows = torch.randint(v // 3, (v, 3))
    a = ToolCallMTPAdapter(d)
    a.init_weights(17)
    models = [a, copy.deepcopy(a)]
    opts = [torch.optim.AdamW(m.parameters(), lr=0.001) for m in models]
    if reference_ce:
        assert dtype == torch.float32  # the reference CPU workspace uses FP32
        workspaces = [CK.DenseBF16CEWorkspace(7, v, d, torch.device('cpu'), alloc_wgrad=False)
                      for _ in models]
    for step in range(3):
        x = torch.randn(n, d).to(dtype)
        targets = torch.randint(v, (n,))
        i2, i3 = torch.randint(n - 1, (23,)), torch.randint(n - 2, (19,))
        captures = []
        for arm, (module, opt) in enumerate(zip(models, opts)):
            h = x.detach().clone().requires_grad_()
            opt.zero_grad(set_to_none=True)
            if not arm:
                dense = lexical.compose_vocab(w.detach(), rows)
                embed = lambda idx, off: dense.index_select(0, targets[idx + off])
            else:
                embed = lambda idx, off: gather(w.detach(), rows, targets, idx, off)
            z2 = module.head2(h[i2], embed(i2, 0))
            z3 = module.head3(h[i3], embed(i3, 0), embed(i3, 1))
            def ce(z, target):
                if not reference_ce:
                    return F.cross_entropy((z @ projection.T).float(), target)
                weights = (target % 3).float() / 2 if step != 1 else torch.zeros_like(target).float()
                return CK.FusedDenseBF16CE.apply(z, projection, target, weights, torch.zeros_like(weights),
                                                 weights.sum(), None, 8.0, workspaces[arm], None, None,
                                                 None, None, 0.0, False, 0.0)
            loss = 0.2 * ce(z2, targets[i2+1]) + 0.1 * ce(z3, targets[i3+2])
            loss.backward()
            assert w.grad is None
            opt.step()
            captures.append([z2, z3, loss, h.grad] + [p.grad for p in module.parameters()]
                            + list(module.parameters()) + [s[k] for s in opt.state.values()
                                                        for k in ('exp_avg', 'exp_avg_sq')])
        for left, right in zip(*captures, strict=True):
            same(left, right)
    print(f'{dtype} reference_cpu_ce={reference_ce}: 3 steps byte-identical, including both head outputs, loss, hidden gradient, adapter gradients/parameters and Adam moments')


if __name__ == '__main__':
    for dt in (torch.float32, torch.bfloat16):
        check(dt)
    check(torch.float32, reference_ce=True)
