"""Run via torch.distributed.run, 2 static Gloo ranks; no GPU submission."""
import json,os,sys,time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cast_training import M,TrainNet,WithEdge,MuonH

torch.set_num_threads(1);dist.init_process_group('gloo');rank=dist.get_rank();assert dist.get_world_size()==2
M.EOS_ID=2047;c=dict(M.CONFIG,hidden=32,inter=64,vocab=2048,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=True)
a=TrainNet(c);a.net.init_weights(55);b=WithEdge(c);b.load_state_dict(a.state_dict());nets=[DDP(m,gradient_as_bucket_view=True) for m in (a,b)];opts=[MuonH(m.net) for m in (a,b)]
g=torch.Generator().manual_seed(93+rank);losses=[];wall=[]
for step in range(6):
    ids=torch.randint(2047,(1,514),generator=g);ids[:,127+rank::128]=2047;cu,mx=M.doc_boundaries(ids);row=[None,None];dt=[0.,0.]
    for j in ((1,0) if step%2 else (0,1)):
        m=nets[j];m.zero_grad(set_to_none=True);dist.barrier();t=time.perf_counter();loss=m(ids,cu,mx);loss.backward();opts[j].step(.006,.002);dt[j]=time.perf_counter()-t;row[j]=loss.item()
    dt=torch.tensor(dt,dtype=torch.float64);dist.all_reduce(dt,op=dist.ReduceOp.MAX);wall.append(dt.tolist());losses.append(row[0]);assert row[0]==row[1]
    assert all(torch.equal(x.grad,y.grad) and torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))
    for tensor in (a.net.lm_head.weight,opts[0].h_mu,opts[0].h_nu):
        v=tensor.detach().clone();dist.broadcast(v,src=0);assert torch.equal(v,tensor)
    assert all(torch.equal(getattr(opts[0],k),getattr(opts[1],k)) for k in ('h_mu','h_nu'))
all_losses=[None,None];dist.all_gather_object(all_losses,losses)
if rank==0:
    assert all_losses[0]!=all_losses[1];print(json.dumps(dict(losses=all_losses,parameters=len(list(a.parameters())),max_rank_seconds=wall)))
dist.destroy_process_group()
