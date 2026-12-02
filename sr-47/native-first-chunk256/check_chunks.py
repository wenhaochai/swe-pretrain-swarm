"""Verify actual block inputs and nontrivial boundary behavior on CPU; not packaged."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import model as M

torch.set_num_threads(1)
c=dict(M.CONFIG,vocab=512,hidden=32,inter=96,heads=4,kv_heads=4,head_dim=8)
net=M.Qwen3(c); net.init_weights(0)
x=torch.arange(810)%512; cu=torch.tensor([0,5,262,810],dtype=torch.int32)
rope=M.rope_tables(len(x),8,c['rope_theta'],'cpu'); layouts=[]; outs=[]
for layer in net.layers:
    layer.register_forward_hook(lambda mod,args,out: layouts.append((args[-2].tolist(),args[-1])))
net.layers[0].register_forward_hook(lambda mod,args,out: outs.append(out.detach().clone()))
y=net.hidden(x,*rope,cu,548)
assert layouts==[([0,5,261,262,518,774,810],256)]+[(cu.tolist(),548)]*5
z=x.clone(); z[262:518]=(z[262:518]+31)%512
alt=net.hidden(z,*rope,cu,548)
assert torch.equal(outs[0][518:],outs[1][518:]) and not torch.equal(y[518:],alt[518:])
assert torch.equal(y[:262],alt[:262]); y.float().square().mean().backward()
assert all(p.grad is not None and p.grad.isfinite().all() for layer in net.layers for p in layer.parameters())
print('810-token test: document-anchored cuts exact; first layer isolated, five upper layers global; finite gradients.')
