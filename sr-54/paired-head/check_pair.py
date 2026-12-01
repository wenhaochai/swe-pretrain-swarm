"""Enumerate the row draws exactly and compare expected loss/hidden/head gradients."""
import itertools
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent/'recipe'))
import paired_ce


torch.manual_seed(0); torch.set_num_threads(1)
for n in range(1,10):
    h=torch.randn(n,8,dtype=torch.float64,requires_grad=True)
    W=torch.randn(17,8,dtype=torch.float64,requires_grad=True)
    w=torch.arange(n,dtype=torch.float64).roll(2) / n
    w[::4]=0.; y=torch.arange(n).roll(1)
    l=torch.nn.functional.cross_entropy(h@W.T,y,reduction='none'); denom=w.sum().clamp_min(1.)
    full=(l*w).sum()/denom
    expected=0*l.sum(); order=w.argsort(stable=True); k=n//2
    for bits in itertools.product([0,1],repeat=k):
        prob=1.; term=0*l.sum()
        for j,b in enumerate(bits):
            i1,i2=order[j],order[-j-1];tot=w[i1]+w[i2]; i=[i1,i2][b]
            p=w[i]/tot if tot>0 else float(b==1); prob*=float(p);term+=l[i]*tot
        if n%2: term+=l[order[k]]*w[order[k]]
        expected=expected+prob*term/denom
    a=torch.autograd.grad(full,(h,W),retain_graph=True);b=torch.autograd.grad(expected,(h,W))
    assert torch.allclose(full,expected,atol=1e-12,rtol=0)
    assert max((x-y).abs().max().item() for x,y in zip(a,b))<1e-12
    for seed in range(40):
        ix,total=paired_ce.sample(w,torch.Generator().manual_seed(seed)); assert ix.unique().numel()==(n+1)//2
        assert ((ix[:k]==order[:k])|(ix[:k]==order[n-k:].flip([0]))).all()
        assert torch.allclose(total.sum(),w.sum())
        assert torch.all((total==0)|(w[ix]>0))
print('Exact loss and both gradients agree at 1e-12 for n=1..9, including zero weights and odd tails; 360 draws respected pair membership, uniqueness and mass.')
