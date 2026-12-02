"""Check per-document interpolation and gradients, including the two learned coefficients."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import model

torch.set_num_threads(1)
for lens in ((1,), (2,), (1,4,2,1,8)):
    n=sum(lens);x=torch.arange(n*8,dtype=torch.float32).reshape(n,8).requires_grad_()
    w=torch.tensor([.35,-.15],requires_grad=True);pos=torch.cat([torch.arange(l) for l in lens])[:,None]
    y=model.shift_ffn(x,pos>=1,pos>=2,w);parts=[]
    for doc in x.split(lens):
        for j,row in enumerate(doc):
            a,b=row[:2],row[2:4];p=doc[j-1,:2] if j else torch.zeros_like(a);q=doc[j-2,2:4] if j>=2 else torch.zeros_like(b)
            parts.append(torch.cat(((1-w[0].tanh())*a+w[0].tanh()*p,(1-w[1].tanh())*b+w[1].tanh()*q,row[4:])))
    ref=torch.stack(parts);torch.testing.assert_close(y,ref);coeff=torch.cos(x.detach())
    for act,exp in zip(torch.autograd.grad(y,(x,w),coeff),torch.autograd.grad(ref,(x,w),coeff)):torch.testing.assert_close(act,exp,rtol=2e-5,atol=2e-5)
print('Shift interpolation, input and coefficient gradients match per-document oracle.')
