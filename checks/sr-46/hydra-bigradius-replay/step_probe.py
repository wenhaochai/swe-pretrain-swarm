"""One synthetic step: distinguish relative head motion from effective gain motion."""
import hashlib
import importlib.util
import math
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

assert sys.flags.isolated and not sys.flags.optimize
torch.set_num_threads(1)
prod = Path('/workspace/inkling2-hydra-preflightfix46/optim_zero1.py')
assert hashlib.sha256(prod.read_bytes()).hexdigest() == 'ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a'
spec = importlib.util.spec_from_file_location('prod', prod)
p = importlib.util.module_from_spec(spec); spec.loader.exec_module(p)
torch.manual_seed(46256)
x = torch.randn(80, 32); labels = torch.randint(0, 256, (80,)); w0 = torch.randn(256, 32)/math.sqrt(32)

def step(scale, gain_lr, decay):
    w = (w0 * scale).requires_grad_(); g = torch.full((32,), 1./scale, requires_grad=True)
    xlocal = x.clone().requires_grad_(); z = F.linear(xlocal*g, w); F.cross_entropy(z, labels).backward()
    # Isolate gradient scaling in the absence of clipping, other parameters or history.
    assert w.grad.norm() < 1 and g.grad.norm() < 1
    grads = (w.grad.clone(), g.grad.clone(), xlocal.grad.clone())
    opt = torch.optim.AdamW([g], lr=gain_lr, weight_decay=decay, foreach=False)
    with torch.no_grad():
        u, sums = p._adamh_sharded_part1(w, w.grad, torch.zeros_like(w), torch.zeros_like(w), torch.tensor(1.), .9, torch.tensor(.02), torch.tensor(.1), torch.tensor(.02), 1e-20)
        p._adamh_sharded_part2(w, u, sums, torch.tensor(.02), torch.float32); opt.step()
        return z.detach(), grads, w/scale, g*scale, F.linear(x*g,w)

std, big, matched = step(1, .002, .01), step(2, .002, .01), step(2, .001, .02)
assert torch.equal(std[0], big[0]) and torch.equal(std[1][0], 2*big[1][0])
assert torch.equal(std[1][1]*2, big[1][1]) and torch.equal(std[1][2], big[1][2])
for b in (big, matched): torch.testing.assert_close(b[2],std[2],rtol=1e-6,atol=1e-8)
# Matched run halves the absolute gain LR and keeps LR*decay constant.
for i in (3,4): torch.testing.assert_close(matched[i],std[i],rtol=1e-5,atol=1e-6)
for name, r in [('standard',std),('double/half',big),('double/half with matched gain step',matched)]:
    gap = (r[4]-std[4]).double().square().mean().sqrt().item()
    gain_step = (r[3]-(1-.002*.01)).double().norm().item()
    print(f'{name}: effective gain move (decay removed) {gain_step:.8f}; poststep logits RMS gap vs standard {gap:.8g}')
assert (big[4]-std[4]).square().mean().sqrt() > .001
