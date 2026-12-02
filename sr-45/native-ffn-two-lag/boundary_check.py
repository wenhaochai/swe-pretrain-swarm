"""Verify both taps and backward accumulation against doc-by-doc slicing."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import model

torch.set_num_threads(1)
for lens in ((1,), (2,), (1,4,2,1,8)):
    n=sum(lens);x=torch.arange(n*8,dtype=torch.float32).reshape(n,8).requires_grad_()
    pos=torch.cat([torch.arange(l) for l in lens])[:,None]
    y=model.shift_ffn(x,pos>=1,pos>=2)
    reference=[]
    for doc in x.split(lens):
        for j,row in enumerate(doc):
            reference.append(torch.cat((doc[j-1,:2] if j else row.new_zeros(2),doc[j-2,2:4] if j>=2 else row.new_zeros(2),row[4:])))
    ref=torch.stack(reference);assert torch.equal(y,ref)
    w=x.detach()+7
    assert torch.equal(torch.autograd.grad(y,x,w)[0],torch.autograd.grad(ref,x,w)[0])
print('Packed shift values and gradients exactly match document-local reference.')
