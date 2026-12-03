"""Compare all unique forward-saved storage in /399 sliding pre (CPU eager)."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def functions(path, conv, view):
    src=path.read_text()
    assert hashlib.sha256(src.encode()).hexdigest()=='b15d1034add4823221888798cba2b762b56723cabd65a32c4a50bf6a08009ec1'
    if view:
        anchor='            kv_raw = kv_raw.contiguous()';assert src.count(anchor)==1
        src=src.replace(anchor,'            pass')
    names={'_sliding_attn_pre','scaled_l2_clip','l2_clip','unweighted_rms_norm_f32'}
    tree=ast.parse(src);tree.body=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert len(tree.body)==len(names)
    env=dict(torch=torch,F=F,static_sconv=conv);exec(compile(tree,str(path),'exec'),env)
    return env['_sliding_attn_pre']


def main(model,op):
    assert hashlib.sha256(op.read_bytes()).hexdigest()=='733de4d92fa058593c57c40422f3617c5d69d8e9e45535f7f8d7ff1b5c71e4e2'
    spec=importlib.util.spec_from_file_location('sconv399',op);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    torch.set_num_threads(1);torch.manual_seed(53)
    for n in (47,129):
        shapes=[(n,1024),(1024,1024),(16,64),(256,1024),(4,1,256),(256,1024),(4,1,256),(16,1024),(256,1024),(16,16)]
        vals=[(torch.randn(shape)*.05).to(torch.float32 if i else torch.bfloat16).requires_grad_() for i,shape in enumerate(shapes)]
        x,wq,qs,wk,kw,wv,vw,ws,wr,rs=vals
        seg=torch.bucketize(torch.arange(n),torch.tensor([1,4,19,n-1]),right=True)
        masks=[(seg[i:]==seg[:-i]).float()[:,None] for i in (1,2,3)]
        ptr=lambda x:x.untyped_storage().data_ptr()
        inputs={ptr(t) for t in vals+masks}; snapshots=[]
        for view in (False,True):
            saved={}; operand=[]
            def save(t):
                if ptr(t) not in inputs:saved[ptr(t)]=t.untyped_storage().nbytes()
                return t
            def conv(t,*args):
                operand.append((t.stride(0),t.untyped_storage().nbytes(),ptr(t)))
                return m.static_sconv(t,*args)
            fn=functions(model,conv,view)
            for v in vals:v.grad=None
            with torch.autograd.graph.saved_tensors_hooks(save,lambda t:t):
                outs=fn(x,x,x,wq,qs,wk,kw,wv,vw,None,None,None,None,None,ws,wr,rs,*masks,16,4,64,16,16.,8.,1e-6)
            assert len(operand)==1 and operand[0][2] in saved
            bytes_saved=sum(saved.values()); live=dict(saved)
            for o in outs:
                if ptr(o) not in inputs:live[ptr(o)]=o.untyped_storage().nbytes()
            sum((o.float()*torch.linspace(-1,1,o.numel()).reshape(o.shape)).mean() for o in outs).backward()
            snap=[t.detach().clone() for t in outs]+[p.grad.clone() for p in vals]
            if snapshots:assert all(torch.equal(a,b) for a,b in zip(snap,snapshots,strict=True))
            snapshots=snap
            print(json.dumps(dict(N=n,view=view,kv_row_stride=operand[0][0],kv_backing=operand[0][1],saved_unique=bytes_saved,
                                  saved_plus_outputs_unique=sum(live.values()),parity='exact' if view else 'reference')),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('sconv',type=Path);a=p.parse_args();main(a.model,a.sconv)
