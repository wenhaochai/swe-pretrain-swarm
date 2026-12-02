"""Synthetic CPU regression for the head_act tensor supplied to main and detached MTP CE."""
import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cuda_kernels as CK
import lexical as LEX
from optim_zero1 import ShardedInklingMuonH


torch.set_num_threads(1)
torch.manual_seed(48)
pieces = [b'', b'Run', b' run', b'runner', b'funner', b'a12', b'a13', b'special']
v, d = len(pieces), 16
rows = LEX.surface_rows(pieces, list(range(v)), specials=[7])
for r in rows.T:
    assert torch.equal(r[r], r) and not torch.equal(r, torch.arange(v))
m = nn.Module()
m.embed = nn.Embedding(v, d)
m.layers = nn.ModuleList()
m.lm_head = nn.Linear(d, v, bias=False)
m.head_surface_rows = rows
LEX.zero_non_owner_(m.lm_head.weight, rows)
opt = ShardedInklingMuonH(m)
ws = CK.DenseBF16CEWorkspace(4, v, d, torch.device('cpu'), surf_rows=rows)
y = torch.arange(11) % v
weights = torch.linspace(.2, 1., len(y))
for step in range(2):
    h = torch.randn(len(y), d, requires_grad=True)
    w = m.lm_head.weight.detach().clone().requires_grad_()
    # Independent explicit gather, also used by the autograd oracle.
    ref_w = torch.cat([w[:, :8], w[rows[:, 0], 8:12], w[rows[:, 1], 12:14], w[rows[:, 2], 14:]], 1)
    logits = h @ ref_w.T
    torch.testing.assert_close(h @ opt.head_act.T, logits, rtol=0, atol=0)
    assert (h @ w.T - logits).abs().max() > .01  # detects using the raw head
    ref = (F.cross_entropy(logits, y, reduction='none') * weights).sum() / weights.sum()
    dh, dw = torch.autograd.grad(ref, (h, w))
    for main in (True, False):
        head = opt.head_act if main else opt.head_act.detach()
        loss = CK.FusedDenseBF16CE.apply(h, head, y, weights, weights, weights.sum(), None,
                                        1., ws, opt.g_head_sh, [], None, None, 0., main, None)
        grad, = torch.autograd.grad(loss, h)
        for actual, expected in ((loss, ref), (grad, dh), (opt.g_head_sh, dw)):
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        print(step, 'main' if main else 'MTP', 'max absolute loss/dH/dW errors:',
              *(float((a.detach() - b.detach()).abs().max()) for a, b in ((loss, ref), (grad, dh), (opt.g_head_sh, dw))))
    if not step:
        before = opt.head_act.clone()
        opt.step(.01, .004, opt.g_head_sh, [])
        assert not torch.equal(opt.head_act, before)
