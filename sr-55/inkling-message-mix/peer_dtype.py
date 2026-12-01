"""python -I -B peer_dtype.py /path/to/sr65-inkling_model.py; isolate the transplanted mix."""
import ast,hashlib,json,sys
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent));from ordered_mix import message_attn_res_all as ours
p=Path(sys.argv[1]);s=p.read_bytes();assert hashlib.sha256(s).hexdigest()=='bae7c36d488d841093114e057b89028eb790a8094951955a9f90b8151beef65a'
tree=ast.parse(s);tree.body=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in ('message_attn_res_all','unweighted_rms_norm_f32')];assert len(tree.body)==2
ns=dict(torch=torch,F=F);exec(compile(tree,str(p),'exec'),ns);peer=ns['message_attn_res_all']
torch.manual_seed(55);torch.set_num_threads(1);reports=[]
for dt in (torch.bfloat16,torch.float32):
    inputs=[torch.randn(65,768).to(dt).requires_grad_() for _ in range(3)]+[torch.randn(6,4,768,requires_grad=True)]
    def run(fn):
        out=fn(inputs[:2],inputs[2],inputs[3],1e-6);return out.detach(),torch.autograd.grad(out,inputs,grad.to(out.dtype))
    grad=torch.randn(6,4,65,768).bfloat16();a,ga=run(ours);b,gb=run(peer);assert torch.equal(a,b.bfloat16()) and all(torch.equal(x,y) for x,y in zip(ga,gb))
    delta=(a.float()-b.float()).abs().max().item();assert (delta==0)==(dt==torch.bfloat16)
    reports.append(dict(input_dtype=str(dt),our_dtype=str(a.dtype),peer_dtype=str(b.dtype),max_delta=delta,exact_grads_for_bf16_representable_cotangent=len(ga)))
print(json.dumps(reports))
