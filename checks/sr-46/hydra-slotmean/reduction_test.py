"""Exercise the actual candidate objective expression on synthetic paired windows."""
import ast
from pathlib import Path
import sys

import torch

assert sys.flags.isolated and not sys.flags.optimize
tree=ast.parse(Path(__file__).with_name('run.py').read_text())
new,=[n.args[1].value for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='replace' and len(n.args)==2 and isinstance(n.args[0],ast.Name) and n.args[0].id=='expr']
old,=[n.value.value for n in ast.walk(tree) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expr' for t in n.targets)]

def coefficients(expr,weights):
    loss=torch.arange(weights.numel(),dtype=torch.float64).reshape_as(weights).requires_grad_()
    env=dict(loss=loss,weights=weights);exec(expr,env);obj=env['obj'];return obj.detach(),torch.autograd.grad(obj,loss)[0]

for counts in ((0,0),(42,42),(0,158),(7,102)):
    w=torch.zeros(2,160,dtype=torch.float64);w[:,1:-1]=.22
    for i,n in enumerate(counts):w[i,1:n+1]=1.
    a,ga=coefficients(old,w);b,gb=coefficients(new,w);d=w.sum(1);slot=w/d[:,None]
    torch.testing.assert_close(ga,slot*(d/d.sum())[:,None]);torch.testing.assert_close(gb,slot/2)
    torch.testing.assert_close(gb.sum(1),torch.full_like(d,.5));assert (gb[:,[0,-1]]==0).all()
    if counts[0]==counts[1]:torch.testing.assert_close(a,b);torch.testing.assert_close(ga,gb)
    else:assert ga[1].sum()>.5 and (ga[w==1].sum()>gb[w==1].sum()) and not torch.isclose(a,b)
print('Passed: equal masses and all-other pairs, maximally skewed and mixed pairs; scalar losses, gradients, row totals and masked endpoints.')
