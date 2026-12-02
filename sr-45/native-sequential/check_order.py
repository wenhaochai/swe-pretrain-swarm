"""Check the eager post-attention block against an explicit sequential residual."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import model

torch.manual_seed(45)
torch.set_num_threads(1)
bf = torch.bfloat16
n, d, width = 9, 16, 40
x, h, attn, wo, wg, wd = [torch.randn(shape, dtype=bf).requires_grad_() for shape in
    [(n,d), (n,d), (n,2,d//2), (d,d), (2*width,d), (d,width)]]
gate = torch.randn(d).requires_grad_()
norm = torch.ones(d).requires_grad_()
params = (x, h, attn, wo, gate, norm, wg, wd)
z = model._qwen_block_post(x,h,attn,wo,gate,norm,1e-6,wg,wd)
scaled = attn.flatten(1).float() * (2*(h.float()*gate).sum(1,keepdim=True).sigmoid())
r = x.float() + F.linear(scaled.to(bf),wo).float()
def ffn(source):
    normalized = F.rms_norm(source.float(), (d,), eps=1e-6) * norm
    a,b = F.linear(normalized.to(bf),wg).chunk(2,-1)
    return F.linear(F.silu(a)*b,wd).float()
expected = (r + ffn(r)).to(bf)
assert torch.equal(z,expected) and not torch.equal(z,(r+ffn(x)).to(bf))
probe = torch.randn_like(z)
for actual,ref in zip(torch.autograd.grad(z,params,probe),torch.autograd.grad(expected,params,probe)):
    assert torch.equal(actual,ref)
print('Sequential forward and all eight gradients match; parallel output differs.')
