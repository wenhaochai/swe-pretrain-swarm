"""Isolate eager autograd view backward; capture aliasing at the fused op boundary."""
import json, torch
from torch.profiler import profile, ProfilerActivity

torch.set_num_threads(1)
class Boundary(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x): return x.unsqueeze(0)
    @staticmethod
    def backward(ctx,g):
        global addr
        addr=g.contiguous().data_ptr()
        return g.squeeze(0)
rows=[]
for noncontig in (False,True):
    n,d=1024,256
    g=torch.randn(d,n).t() if noncontig else torch.randn(n,d)
    for view in ('select','squeeze'):
        x=torch.randn(n,d,requires_grad=True);out=Boundary.apply(x);y=out[0] if view=='select' else out.squeeze(0)
        with profile(activities=[ProfilerActivity.CPU],profile_memory=True) as p:
            dx,=torch.autograd.grad(y,x,g)
        assert torch.equal(dx,g)
        rows.append(dict(view=view,noncontiguous=noncontig,contiguous_alias=addr==g.data_ptr(),select_backward_bytes=sum(e.cpu_memory_usage for e in p.events() if e.name=='aten::select_backward')))
assert rows[0]['select_backward_bytes']==g.numel()*g.element_size() and rows[1]['select_backward_bytes']==0 and rows[1]['contiguous_alias']
print(json.dumps(rows,indent=2))
