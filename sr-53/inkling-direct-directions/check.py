"""Equal optimizer steps on actual Gloo DDP gradient bucket views."""
import copy,os,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import distributed as dist
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p));import optim_direct as B;sys.path.insert(0,str(p.parent/'inkling-group-directions'));import optim_group as A
sys.path.insert(0,str(p.parent/'inkling-dkv-pilot'));import train as T,model as M

def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    elif isinstance(a,torch.Tensor):assert torch.equal(a,b) and torch.isfinite(a).all()
    else:assert a==b

def main():
    torch.set_num_threads(1);dist.init_process_group('gloo');rank=dist.get_rank();assert dist.get_world_size()==2;torch.manual_seed(5387)
    c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False);net=T.TrainNet(c);net.net.init_weights(5387);net.fn=T.reference;net.check=None
    nets=[net,copy.deepcopy(net)];runs=[torch.nn.parallel.DistributedDataParallel(n,gradient_as_bucket_view=True) for n in nets];opts=[op.MuonH(n.net) for op,n in zip((A,B),nets)];data=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32);rng=np.random.default_rng(5387)
    for step in range(6):
        if step==3:opts[1].load_state_dict(copy.deepcopy(opts[0].state_dict()))
        off=int(rng.integers(len(data)-64+1))+rank*32;ids=torch.tensor(data[off:off+32].astype(np.int64))[None];cu,mx=M.doc_boundaries(ids);records=[]
        for n,r,o in zip(nets,runs,opts):
            n.zero_grad(set_to_none=True);loss=r(ids,cu,mx);loss.backward();assert all(p.grad._base is not None for p in o.muon);stats=o.step(.006,.002);records.append((loss,stats))
        equal(*records);equal(nets[0].state_dict(),nets[1].state_dict());equal(opts[0].state_dict(),opts[1].state_dict());equal([p.grad for p in nets[0].parameters()],[p.grad for p in nets[1].parameters()]);print(rank,step,float(loss.detach()),'matched',flush=True)
    dist.destroy_process_group()
if __name__=='__main__':main()
