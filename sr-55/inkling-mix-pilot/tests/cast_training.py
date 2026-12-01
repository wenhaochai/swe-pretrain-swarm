"""Multi-update CPU transfer of private cast edges. Reduced Inkling, three CE chunks."""
import json,statistics,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
here=Path(__file__).resolve().parent;sys.path[:0]=[str(here),str(here.parent)]
from cast_edge import CastEdge
from train import M,TrainNet,MuonH

class WithEdge(TrainNet):
    def forward(self,ids,cu,mx):
        h=self.net.hidden(ids.flatten(),cu,mx).view(*ids.shape,-1);w=self.net.lm_head.weight;v=w.detach().bfloat16()
        def ce(x,y):return F.cross_entropy(F.linear(x,CastEdge.apply(w,v)).float(),y,reduction='sum')
        x=h[:,:-1].reshape(-1,h.size(-1));y=ids[:,1:].flatten()
        return sum(checkpoint(ce,x[i:i+256],y[i:i+256],use_reentrant=False) for i in range(0,len(y),256))/len(y)

if __name__=='__main__':
    torch.set_num_threads(1);torch.manual_seed(55);M.EOS_ID=2047
    c=dict(M.CONFIG,hidden=32,inter=64,vocab=2048,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=True)
    a=TrainNet(c);a.net.init_weights(55);b=WithEdge(c);b.load_state_dict(a.state_dict());models=[a,b];opts=[MuonH(m.net) for m in models];times=[[],[]];losses=[]
    for step in range(6):
        ids=torch.randint(2047,(1,514));ids[:,127::128]=2047;cu,mx=M.doc_boundaries(ids);row=[None,None]
        for j in ((1,0) if step%2 else (0,1)):
            m=models[j];t=time.perf_counter();m.zero_grad(set_to_none=True);loss=m(ids,cu,mx);loss.backward();opts[j].step(.006,.002);times[j].append(time.perf_counter()-t);row[j]=loss.item()
        assert row[0]==row[1];losses.append(row[0]);assert all(torch.equal(x.grad,y.grad) and torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))
        for k in ('h_mu','h_nu'):assert torch.equal(getattr(opts[0],k),getattr(opts[1],k))
    print(json.dumps(dict(losses=losses,parameters=len(list(a.parameters())),seconds=times,median_after_first=[statistics.median(v[1:]) for v in times])))
