"""Ordered mix with repeated states and noncontiguous token views; eager CPU only."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from ordered_mix import message_attn_res_all
p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
s=importlib.util.spec_from_file_location('owner',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
torch.set_num_threads(1);rows=[]
for seed in (55,71):
    torch.manual_seed(seed);x=torch.randn(67,128).bfloat16().requires_grad_();q=torch.randn(6,4,64,requires_grad=True);saved=x.detach().clone();g=torch.randn(6,4,65,64).bfloat16()
    def run(fn):
        a=x[:65,::2];b=x[1:66,::2];assert not a.is_contiguous();out=fn([a,a],b,q,1e-6);return out.detach(),torch.autograd.grad(out,(x,q),g)
    a,ga=run(m.message_attn_res_all);b,gb=run(message_attn_res_all);assert torch.equal(a,b) and all(torch.equal(u,v) for u,v in zip(ga,gb)) and torch.equal(saved,x)
    assert ga[0][:,1::2].count_nonzero()==0 and ga[0][:,::2].count_nonzero()>0
    rows.append(dict(seed=seed,output_elements=a.numel(),nonzero_base_grad=int(ga[0].count_nonzero()),max_query_grad=ga[1].abs().max().item()))
print(json.dumps(rows))
