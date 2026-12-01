"""Isolate interpreter dot arithmetic from packing, masking and attention."""
import os
import torch,triton
import triton.language as tl

@triton.jit
def dot(a,b,o):
    i=tl.arange(0,16);ij=i[:,None]*16+i[None,:]
    x=tl.load(a+ij);y=tl.load(b+ij);tl.store(o+ij,tl.dot(x,y))

assert os.environ.get('TRITON_INTERPRET')=='1'
for dt in (torch.float32,torch.float16,torch.bfloat16):
    x=torch.eye(16,dtype=dt);o=torch.empty((16,16));dot[(1,)](x,x,o)
    print(dt,'I @ I, diagonal/off-diagonal',o[0,0].item(),o[0,1].item(),'exact',torch.equal(o,x.float()),flush=True)
