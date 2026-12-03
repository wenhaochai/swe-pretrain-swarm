"""Projection stage eager CPU cost census at diagnostic widths; no speed estimates."""
from collections import Counter
import json
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode
sys.path.insert(0,str(Path(__file__).resolve().parent/'job'))
import model as M
import inkling_pack_control as pack


class Census(TorchDispatchMode):
    def __init__(self):
        super().__init__(); self.mm=0; self.bytes=Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out=func(*args,**(kwargs or {}))
        if func == torch.ops.aten.mm.default:
            self.mm+=1
        if func in (torch.ops.aten.cat.default,torch.ops.aten.clone.default):
            self.bytes[str(func)]+=out.numel()*out.element_size()
        return out


def run(fn,args):
    # Exclude pre-existing inputs/weights/masks. Retain handles for the duration
    # of the census so addresses cannot be recycled across saves.
    def key(x): return x.untyped_storage().data_ptr()
    inputs={key(x) for x in args if isinstance(x,torch.Tensor)}; saved={}
    def save(x):
        if key(x) not in inputs: saved[key(x)]=x.untyped_storage()
        return x
    for x in args:
        if isinstance(x,torch.Tensor): x.grad=None
    with Census() as fwd, torch.autograd.graph.saved_tensors_hooks(save,lambda x:x):
        outs=fn(*args)
    if not isinstance(outs,tuple): outs=(outs,)
    with Census() as bwd:
        sum(x.float().sum() for x in outs).backward()
    return dict(forward_mm=fwd.mm,backward_mm=bwd.mm,save_hook_unique_bytes=sum(s.nbytes() for s in saved.values()),
                forward_cat_bytes=fwd.bytes['aten.cat.default'],forward_clone_bytes=fwd.bytes['aten.clone.default'])


def main():
    torch.manual_seed(53);torch.set_num_threads(1)
    ref=(M._SLIDE_PRE,M._MLP_POST);pack.patch(M); packed=(M._SLIDE_PRE,M._MLP_POST)
    c=M.CONFIG; d,i,h,kv,hd,dr=(c[k] for k in ('hidden','inter','heads','kv_heads','head_dim','d_rel'))
    def t(*shape,dtype=torch.float32):return torch.randn(shape,dtype=dtype).requires_grad_()
    for n in (64,256):
        masks=M.build_doc_meta(torch.tensor([0,1,n//2,n],dtype=torch.int32),n,8192,.1)[-3:]
        x=t(n,d,dtype=torch.bfloat16)
        slide=(x,x,x,t(h*hd,d),t(h,hd),t(kv*hd,d),t(4,1,kv*hd),t(kv*hd,d),t(4,1,kv*hd),
               t(h,d),t(h*dr,d),t(h,dr),*masks,h,kv,hd,dr,16.,8.,1e-6)
        mlp=(t(n,d),t(d),t(i,d),t(i,d),t(d,i),t(4,1,d),*masks,4.,25.,1e-6)
        for k,(stage,args) in enumerate((('slide',slide),('mlp',mlp))):
            a,b=run(ref[k],args),run(packed[k],args)
            assert a['forward_mm']-b['forward_mm']==(4 if k==0 else 1) and a['backward_mm']==b['backward_mm']
            print(json.dumps(dict(N=n,stage=stage,reference=a,packed=b)),flush=True)


if __name__=='__main__': main()
