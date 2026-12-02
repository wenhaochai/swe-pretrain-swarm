"""Exercise selected custom Functions and check the relative projection across updates."""
import os,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import train_drel as t
from optim import newton_schulz,norm_preserving
assert os.environ.get('TRITON_INTERPRET')=='1';torch.set_num_threads(1);torch.manual_seed(5383)
arms=t.G.models((sys.argv[1],Path(t.M.__file__)))
def scalar_range(*args):return range(*(v.handle.data.item() if hasattr(v,'handle') else v for v in args))
for m in arms:
    for op in ('fwd','bwd_dq_drel','bwd_dkv'):getattr(m,'_inkling_attn_'+op+'_kernel').fn.__globals__['range']=scalar_range
    m.DKV_WARPS=4
n=131;r=129;ds=torch.tensor([0]*65+[65]*66,dtype=torch.int32);de=torch.tensor([65]*65+[n]*66,dtype=torch.int32);initial=torch.randn(r,16)/4
weights=[initial.clone().requires_grad_() for _ in range(2)];mom=[torch.zeros_like(initial) for _ in weights]
for i,step in enumerate((2,6,10,14,17,18)):
    xs=[torch.randn(shape).half() for shape in [(n,6,64),(n,2,64),(n,2,64),(n,6,16)]];s=torch.randn(n,6);target=torch.randn(n,6,64);window=(65 if i%2 else 0);records=[]
    for idx,(W,buf) in enumerate(zip(weights,mom)):
        _,route=t.select(arms,step,False,idx==0);want=int(idx==1 and i in (1,2));assert t.M._InklingTritonAttn is arms[want]._InklingTritonAttn and route==('zero','tail')[want]
        y=t.M._InklingTritonAttn.apply(*xs,W,s,ds,de,bool(window),window or 1024,r);loss=(y.float()-target).square().mean();g,=torch.autograd.grad(loss,W);records.append((y,loss,g));assert 0<g.norm()<1
        with torch.no_grad():buf.mul_(.95).add_(g);W.copy_(norm_preserving(W,newton_schulz(g+.95*buf),.006))
    for a,b in (*zip(*records),weights,mom):assert torch.equal(a,b) and torch.isfinite(a).all()
    print(step,route,window,loss.item(),flush=True)
