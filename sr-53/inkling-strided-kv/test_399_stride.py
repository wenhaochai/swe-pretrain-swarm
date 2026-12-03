"""Run the pinned nanotb/399 paired-K/V convolution on nonzero-offset views."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import torch


def main(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='733de4d92fa058593c57c40422f3617c5d69d8e9e45535f7f8d7ff1b5c71e4e2'
    spec=importlib.util.spec_from_file_location('sconv399',path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    interpreter=os.environ.get('TRITON_INTERPRET')=='1'
    if interpreter: assert m._HAS_TRITON
    torch.manual_seed(53);torch.set_num_threads(1)
    for n in (47,129):
        seg=torch.bucketize(torch.arange(n),torch.tensor([1,4,19,n-1]),right=True)
        masks=[(seg[i:]==seg[:-i]).float()[:,None] for i in (1,2,3)]
        for dtype in (torch.float32,torch.bfloat16):
            base=torch.randn(n,1808,dtype=dtype);w=torch.randn(4,1,512);dy=torch.randn(n,512,dtype=dtype)
            # [Q=1024 | KV=512 | sink=16 | rel=256]: true row stride and storage offset.
            def run(dense):
                p=base.clone().requires_grad_(); weights=w.clone().requires_grad_(); kv=p[:,1024:1536]
                assert kv.stride()==(1808,1) and kv.storage_offset()==1024
                operand=kv.contiguous() if dense else kv; retained=[]
                def save(t):
                    if t is operand: retained.append(t.untyped_storage().nbytes())
                    return t
                with torch.autograd.graph.saved_tensors_hooks(save,lambda t:t):
                    y=m.static_sconv(operand,weights,*masks)
                assert retained==[n*(512 if dense else 1808)*p.element_size()],retained
                y.backward(dy);return y.detach(),p.grad,weights.grad
            ref,got=run(True),run(False)
            errors=[float((a.float()-b.float()).abs().max()) for a,b in zip(ref,got)]
            print(json.dumps(dict(N=n,dtype=str(dtype),interpreter=interpreter,output_dpacked_dtaps=errors)),flush=True)
            assert all(torch.equal(a,b) for a,b in zip(ref,got))
            assert not torch.count_nonzero(got[1][:,:1024]) and not torch.count_nonzero(got[1][:,1536:])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('pinned_sconv',type=Path);main(p.parse_args().pinned_sconv)
