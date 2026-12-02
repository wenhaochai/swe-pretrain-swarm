"""Independent per-vector Euclidean projection oracle for value RMS capping."""
from pathlib import Path
import math,sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import model

torch.manual_seed(19)
x=(torch.randn(7,3,16)*torch.tensor([.15,1.2,3.])[None,:,None]).requires_grad_()
y=model.cap_value_rms(x)
ref=torch.stack([torch.stack([v if v.norm().item() <= math.sqrt(16) else v*(math.sqrt(16)/v.norm()) for v in t]) for t in x]);torch.testing.assert_close(y,ref)
w=torch.randn_like(x)
a,b=(torch.autograd.grad(z,x,w)[0] for z in (y,ref));torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-5)
assert torch.equal(x[:,0],y[:,0]);assert torch.equal(model.cap_value_rms(torch.zeros_like(x)),torch.zeros_like(x));print('Subunit and zero values unchanged; above-unit output and gradients match Euclidean projection.')
