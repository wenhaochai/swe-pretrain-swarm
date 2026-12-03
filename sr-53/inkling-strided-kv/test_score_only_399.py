"""Exercise the guarded /399 route during train, scoring, train in one process."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_only_399 import render


def stage(src,conv):
    tree=ast.parse(src);names={'_sliding_attn_pre','l2_clip','scaled_l2_clip','unweighted_rms_norm_f32'}
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(tree.body)==4
    env=dict(torch=torch,F=F,static_sconv=conv);exec(compile(tree,'stage399','exec'),env);return env['_sliding_attn_pre']


def main(model,sconv):
    src=model.read_bytes();patched=render(src,sconv.read_bytes());spec=importlib.util.spec_from_file_location('sconv399',sconv)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);seen=[]
    def conv(x,*rest):
        seen.append(x.stride(0));return m.static_sconv(x,*rest)
    ref,new=(stage(s,conv) for s in (src,patched));torch.set_num_threads(1);torch.manual_seed(53)
    n=47;t=lambda *s:(torch.randn(s)*.05).requires_grad_(); x=t(n,1024).detach().bfloat16().requires_grad_()
    ws=[t(1024,1024),t(16,64),t(256,1024),t(4,1,256),t(256,1024),t(4,1,256),t(16,1024),t(256,1024),t(16,16)]
    seg=torch.bucketize(torch.arange(n),torch.tensor([1,4,19,n-1]),right=True);masks=[(seg[i:]==seg[:-i]).float()[:,None] for i in (1,2,3)]
    args=(x,x,x,*ws[:6],None,None,None,None,None,*ws[6:],*masks,16,4,64,16,16.,8.,1e-6)
    for grad in (True,False,True):
        results=[];rows=[]
        for op in (ref,new):
            seen.clear();saves=[]
            storages={}
            def save(a):
                s=a.untyped_storage();key=s.data_ptr()
                if key not in storages:storages[key]=len(storages)
                saves.append((storages[key],s.nbytes(),a.storage_offset(),a.shape,a.stride()));return a
            with torch.set_grad_enabled(grad),torch.autograd.graph.saved_tensors_hooks(save,lambda v:v):
                y=op(*args)
            out=[v.detach() for v in y];g=torch.autograd.grad(sum(v.float().square().mean() for v in y),[x,*ws]) if grad else ()
            results.append([*out,*g]);rows.append([seen[:],saves])
        assert all(torch.equal(a,b) for a,b in zip(*results,strict=True))
        assert rows[0][0]==[512] and rows[1][0]==[512 if grad else 1808]
        assert rows[0][1]==rows[1][1] and bool(rows[1][1])==grad
        print(json.dumps(dict(grad=grad,input_strides=[r[0][0] for r in rows],saved_tensors=len(rows[1][1]),exact=True)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('model',type=Path);p.add_argument('sconv',type=Path);a=p.parse_args();main(a.model,a.sconv)
