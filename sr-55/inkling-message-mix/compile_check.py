"""CPU AOTAutograd capture of ordered mix, no Inductor or device speed claim."""
import json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from ordered_mix import message_attn_res_all as eager

torch.manual_seed(55);torch.set_num_threads(1)
backend=sys.argv[1] if len(sys.argv)>1 else 'aot_eager';assert backend in ('aot_eager','inductor')
compiled=torch.compile(eager,backend=backend,fullgraph=True);rows=[]
for n,k in ((32,1),(65,3),(32,1)):
    xs=[torch.randn(n,64).bfloat16().requires_grad_() for _ in range(k)]+[torch.randn(6,4,64,requires_grad=True)]
    grad=torch.randn(6,4,n,64).bfloat16();snap=[x.detach().clone() for x in xs]
    def run(fn):
        y=fn(xs[:-2],xs[-2],xs[-1],1e-6);return y.detach(),torch.autograd.grad(y,xs,grad)
    a,ga=run(eager);b,gb=run(compiled);delta=[(x.float()-y.float()).abs().max().item() for x,y in zip(ga,gb)]
    rows.append(dict(n=n,states=k,grad_max_delta=delta,output_exact=torch.equal(a,b),output_max_delta=(a.float()-b.float()).abs().max().item(),inputs_unchanged=all(torch.equal(x,y) for x,y in zip(xs,snap))))
print(json.dumps(rows),flush=True)
assert all(r['output_exact'] and not any(r['grad_max_delta']) and r['inputs_unchanged'] for r in rows)
