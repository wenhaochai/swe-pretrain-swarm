"""CPU preflight: production dimensions separately from a single unbroken 32K sequence."""
import gc,json,sys,time
from pathlib import Path
import torch

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'recipe'))
import model as M

torch.set_num_threads(1)
expected=[2048,1536,768,512,256,0]*4
# Meta dispatch exercises the installed ATen ABI, not Hopper kernel numerics.
for window in (0, 256, 512, 768, 1536, 2048):
    q,k,v=[torch.empty(64,h,64,device='meta',dtype=torch.bfloat16,requires_grad=True) for h in (16,4,4)]
    cu=torch.empty(3,device='meta',dtype=torch.int32)
    y=M._FA2VarlenFallback.apply(q,k,v,cu,32,window)
    grads=torch.autograd.grad(y,(q,k,v),grad_outputs=torch.ones_like(y))
    assert all(a.shape==b.shape for a,b in zip(grads,(q,k,v)))
with torch.inference_mode():
    prod=M.ParallelQwen3Winner();prod.reset_parameters(0)
    assert [b.window for b in prod.layers]==expected
    cu=torch.tensor([0,15,37],dtype=torch.int32);ids=torch.arange(37)
    h=prod.hidden(ids,cu,22);out=prod.lm_head(h);assert out.shape==(37,32768) and out.isfinite().all()
    count=sum(p.numel() for p in prod.parameters());del prod,h,out;gc.collect()
    # Same production depth, widths and sequence length; reduce channels and vocab for CPU.
    c=dict(M.CONFIG,vocab=32,bos_id=30,eos_id=31,hidden=8,inter=16,heads=1,kv_heads=1,head_dim=8)
    net=M.ParallelQwen3Winner(c);net.reset_parameters(0);m=M._M(net,None,'cpu',32768)
    x=(torch.arange(32768)%29)[None];t=time.monotonic();z=m.logits(x)
    assert z.shape==(1,32768,32) and z.isfinite().all();elapsed=time.monotonic()-t
    prefix=x[:,:2257].clone();assert torch.equal(z[:,:2257],m.logits(prefix))
    small=x[:,:2112].clone();small[0,100]=31;y=m.logits(small);changed=small.clone();changed[0,:100]=7
    assert torch.equal(m.logits(changed)[:,101:],y[:,101:]);assert torch.equal(m.logits(small),y)
print(json.dumps(dict(production_parameters=count,production_forward_tokens=37,windows=expected,length_test=list(z.shape),length_test_hidden=8,unbroken_32k_forward_s=elapsed,prefix_exact=True,eos_isolation=True,repeat_exact=True)))
