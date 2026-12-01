"""Actual (query count, state count) calls for sr-71, not a timing benchmark."""
import collections,json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import M,TrainNet

torch.set_num_threads(1);ref=M._BLOCK_AR

def run(checkpoint):
    c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=checkpoint)
    net=TrainNet(c);net.net.init_weights(55)
    ids=torch.arange(32).view(1,-1);cu,mx=M.doc_boundaries(ids)
    visits={k:collections.Counter() for k in ('forward','replay')};phase='forward'
    def traced(states,partial,query,eps):
        q=1 if query.ndim==1 else query.shape[0];visits[phase][f'{q}q_{len(states)+1}states']+=1
        return ref(states,partial,query,eps)
    M._BLOCK_AR=traced
    try:
        loss=net(ids,cu,mx);phase='replay';loss.backward()
    finally:M._BLOCK_AR=ref
    return visits,loss.detach(),{n:p.grad for n,p in net.named_parameters()}

a,x,g=run(False);b,y,h=run(True)
assert a['forward']==b['forward'] and not a['replay'] and b['replay']
assert torch.equal(x,y) and g.keys()==h.keys() and all(torch.equal(g[k],h[k]) for k in g)
print(json.dumps(dict(with_checkpoint=b,loss=y.item(),matched_gradients=len(g))))
