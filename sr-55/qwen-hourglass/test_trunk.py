"""Synthetic CPU acceptance test. python -I -B test_trunk.py"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import qwen_reference as Q
from hourglass import Hourglass

torch.manual_seed(55); torch.set_num_threads(1)
c=dict(Q.CONFIG,hidden=64,inter=128,heads=2,kv_heads=2,head_dim=32,layers=4,vocab=128)
m=Hourglass(c); m.init_weights(55)
ids=torch.randint(0,120,(128,)); pos=torch.arange(128)
C,S=Q.rope_tables(128,32,c['rope_theta'],'cpu')
def run(row, boundaries):
    cu=torch.tensor(boundaries,dtype=torch.int32); starts=pos.new_zeros(len(row)); starts[cu[:-1].long()]=cu[:-1].long(); rel=pos[:len(row)]-starts.cummax(0).values
    return m.hidden(row,C[rel],S[rel],cu,int(cu.diff().max()))
seen=[]
hooks=[b.register_forward_pre_hook(lambda _,a:seen.append(len(a[0]))) for b in m.layers]
cu=[0,1,6,47,128]; before=run(ids,cu); assert seen==[128,35,35,128],seen
for h in hooks: h.remove()
with torch.no_grad():
    for cut in [1,5,6,46,47,63,64,65,127]:
        alt=ids.clone(); alt[cut:]=(alt[cut:]+1)%120
        assert torch.equal(run(alt,cu)[:cut],before[:cut])
    alt=ids.clone(); alt[:47]=(alt[:47]+10)%120
    assert torch.equal(run(alt,cu)[47:],before[47:])
    alt=ids.clone(); alt[65:]=(alt[65:]+1)%120
    changed=run(alt,[0,1,6,47,66,69,75,128]); err=(changed[:65]-before[:65]).abs().max().item()
    print('boundary-changing prefix hidden max error',err)
    assert err < 1e-3
loss=torch.nn.functional.cross_entropy(m.lm_head(before.float()),ids.roll(-1));loss.backward()
assert all(p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()>0 for p in m.parameters())
print('PASS',seen,'loss',float(loss.detach()),'gradient tensors',len(list(m.parameters())))
