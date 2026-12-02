"""Exercise live filters at packed boundaries and compare zero taps to the parent."""
import importlib.util
import json
from pathlib import Path
import torch


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


here = Path(__file__).resolve().parent
m = load('conv',here/'recipe/model.py'); parent = load('gate',here.parent/'native32-late-gate/recipe/model.py')
torch.set_num_threads(1); torch.manual_seed(19)
c = dict(m.CONFIG, hidden=16, inter=32, layers=3, heads=2, kv_heads=2, head_dim=8, vocab=256)
x = torch.randint(0,256,(22,)); cu = torch.tensor([0,1,5,7,10,22],dtype=torch.int32); co,si=m.rope_tables(22,8,c['rope_theta'],'cpu')
a,b = m.Qwen3(c),parent.Qwen3(c); a.init_weights(4); b.init_weights(4)
z = a.hidden(x,co,si,cu,12); assert torch.equal(z,b.hidden(x,co,si,cu,12))
(z.float()*torch.randn_like(z.float())).sum().backward()
for blk in a.layers:
    for w in (blk.ktaps,blk.vtaps):
        assert torch.isfinite(w.grad).all() and (w.grad.reshape(3,-1).abs().sum(1)>0).all()
        with torch.no_grad(): w.normal_(0,.3)
with torch.no_grad():
    y = a.hidden(x,co,si,cu,12); assert not torch.equal(y,z)
    for lo,hi in zip(cu.tolist(),cu.tolist()[1:]):
        part = a.hidden(x[lo:hi],co[lo:hi],si[lo:hi],torch.tensor([0,hi-lo],dtype=torch.int32),hi-lo)
        assert torch.equal(y[lo:hi],part)
    alt=x.clone(); alt[15:]=(alt[15:]+1)%256; assert torch.equal(y[:15],a.hidden(alt,co,si,cu,12)[:15])
print(json.dumps(dict(identity=True, all_lag_gradients=True, packed_equals_separate=True, active_taps_causal=True)))
