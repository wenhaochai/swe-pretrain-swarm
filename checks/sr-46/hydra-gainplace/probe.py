"""Compare two functionally identical initial logits with different trainable parameters."""
from pathlib import Path
import hashlib, runpy
import torch

src = Path('/workspace/hydra-headalign46/probe.py')
assert hashlib.sha256(src.read_bytes()).hexdigest()=='4186bb91616e9d0be09343e1de4268a156e8e3039ba56febf7d4c1d8a3b17fd4'
model = runpy.run_path(str(src))['model']
optfile = Path('/workspace/inkling2-hydra-preflightfix46/optim_zero1.py')
assert hashlib.sha256(optfile.read_bytes()).hexdigest()=='ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a'
torch.set_num_threads(1)


@torch.no_grad()
def fullsize():
    net=model.Inkling2Mini(); net.init_weights(46211); net.eval()
    ids=torch.randperm(32768-16,generator=torch.Generator().manual_seed(1024))[:64].view(1,-1)
    wrapper=model._M(net,None,'cpu',64).eval()
    full=wrapper.logits(ids); w=net.lm_head.weight; norm=w.norm().item()
    w.mul_(.5); a=wrapper.logits(ids); halfnorm=w.norm().item()
    w.mul_(2); net.norm.fill_(.5); b=wrapper.logits(ids); gainnorm=w.norm().item()
    assert a.equal(b) and a.equal(full*.5) and norm==2*halfnorm==gainnorm
    print('Default 12x1024 wrapper, V=32768: identical half logits at all',a.numel(),'cells; head Frobenius norms aligned / half-head / half-gain',norm,halfnorm,gainnorm)


def partials():
    # Isolate post-trunk RMS and linear head; hidden input is before the gain.
    rng=torch.Generator().manual_seed(753); t,d,v=64,128,2048
    base=torch.randn(t,d,generator=rng); w=torch.randn(v,d,generator=rng)/d**.5
    y=torch.randint(v,(t,),generator=rng)
    def gradients(scale_w,scale_g):
        x=base.clone().requires_grad_(); head=(w*scale_w).requires_grad_(); gain=torch.full((d,),scale_g,requires_grad=True)
        logits=torch.nn.functional.linear(model.rms_norm_f32(x,gain,1e-6),head)
        loss=torch.nn.functional.cross_entropy(logits,y); return torch.autograd.grad(loss,(x,head,gain))
    a=gradients(.5,1.); b=gradients(1.,.5)
    for lhs,rhs in zip((a[0],a[1],a[2]),(b[0],2*b[1],.5*b[2]),strict=True):
        assert lhs.norm()>0; torch.testing.assert_close(lhs,rhs,atol=1e-8,rtol=1e-6)
    print('Half-head / half-gain gradient norm ratios: before RMS, head, gain',*[float(x.norm()/y.norm()) for x,y in zip(a,b)])


if __name__=='__main__': fullsize(); partials()
