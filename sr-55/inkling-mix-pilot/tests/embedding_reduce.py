"""Two CPU Gloo ranks. Compare dense and active-row communication, not sparse Adam."""
import json,torch
import torch.distributed as dist
from torch.nn import functional as F

torch.set_num_threads(1);dist.init_process_group('gloo');rank=dist.get_rank();assert dist.get_world_size()==2
torch.manual_seed(55);a=torch.nn.Parameter(torch.randn(512,32));b=torch.nn.Parameter(a.detach().clone());opts=[torch.optim.Adam([p],lr=.002) for p in (a,b)];counts=[];idle_changes=[]
for step in range(8):
    # Shared and rank-private IDs, repeats, and disjoint successive active sets.
    base=64*(step%4);ids=torch.tensor([base,base+1,base+1,base+rank+2,base+rank+2]);allids=[torch.empty_like(ids) for _ in range(2)];dist.all_gather(allids,ids);active=torch.cat(allids).unique();counts.append(len(active));before=a.detach().clone();mask=torch.ones(512,dtype=torch.bool);mask[active]=False
    for j,p in enumerate((a,b)):
        opts[j].zero_grad();F.embedding(ids,p).square().mean().backward()
        if j==0:dist.all_reduce(p.grad);p.grad.div_(2)
        else:
            v=p.grad.index_select(0,active);dist.all_reduce(v);p.grad.index_copy_(0,active,v.div_(2))
        opts[j].step()
    assert torch.equal(a.grad,b.grad) and torch.equal(a,b)
    for k in ('exp_avg','exp_avg_sq'):assert torch.equal(opts[0].state[a][k],opts[1].state[b][k])
    cross=a.detach().clone();dist.broadcast(cross,0);assert torch.equal(a,cross)
    idle_changes.append(int(((a.detach()!=before).any(dim=1)&mask).sum()))
assert any(idle_changes)
if rank==0:print(json.dumps(dict(active_counts=counts,changed_inactive_rows=idle_changes,steps=len(counts),equal_grad_weights_moments=True)))
dist.destroy_process_group()
