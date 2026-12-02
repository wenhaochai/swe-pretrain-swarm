"""Compare integrated native model with the trajectory-screen recipe; no data or checkpoint inputs."""
import importlib.util,sys
from pathlib import Path
import torch

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'recipe'));import model
path=here.parents[1]/'sr-12/exp04-a15m-qwen3-winner/model.py'
spec=importlib.util.spec_from_file_location('parent_model',path);parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
torch.set_num_threads(1)
c=dict(model.CONFIG,hidden=64,inter=160,heads=4,kv_heads=2,head_dim=16,vocab=257,layers=24,sliding_window_size=64)
a=parent.ParallelQwen3Winner(c);b=model.ParallelQwen3Winner(c);a.reset_parameters(1);b.reset_parameters(1)
with torch.no_grad():
    # Reconstruct the registered CPU treatments exactly, including embedding rounding.
    gen=torch.Generator().manual_seed(1);z=torch.nn.init.trunc_normal_(torch.empty_like(a.embed.weight),0.,1.,-3.,3.,generator=gen);a.embed.weight.copy_(z*.02)
    for i,blk in enumerate(a.layers):
        blk.window=[128,96,48,32,16,0][i%6];blk.o_proj.weight.mul_(.25);blk.down_proj.weight.mul_(.25)
sa,sb=a.state_dict(),b.state_dict();assert sa.keys()==sb.keys() and all(torch.equal(v,sb[k]) for k,v in sa.items())
x=torch.arange(562)%257;cu=torch.tensor([0,271,562],dtype=torch.int32);out=[]
for net in (a,b):
    y=net.lm_head(net.hidden(x,cu,291)).float();torch.nn.functional.cross_entropy(y[:-1],x[1:]).backward();out.append(y.detach())
assert torch.equal(*out)
for (name,p),(n,q) in zip(a.named_parameters(),b.named_parameters()):assert name==n and p.grad is not None and torch.equal(p.grad,q.grad),name
print(f'Exact parity: {len(sa)} initialized tensors, packed logits and all gradients in 24 layers.')
