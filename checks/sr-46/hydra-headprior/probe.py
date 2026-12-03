"""Synthetic conditional losses and gradients at production-shape initialization."""
import hashlib
import math
from pathlib import Path
import runpy
import torch

prior = Path('/workspace/hydra-headalign46')
assert hashlib.sha256((prior/'probe.py').read_bytes()).hexdigest()=='4186bb91616e9d0be09343e1de4268a156e8e3039ba56febf7d4c1d8a3b17fd4'
model=runpy.run_path(str(prior/'probe.py'))['model']
torch.set_num_threads(1)


def summary(z, w, ids):
    # Classes are either current input ID or a uniform draw over all other IDs.
    v=z.shape[-1]; lp=z.double().log_softmax(-1); p=lp.exp(); w=w.double()
    idx=torch.arange(len(ids)); same=lp[idx,ids]; b_rep=-same/math.log(2)
    b_diff=-(lp.sum(1)-same)/((v-1)*math.log(2))
    # Natural-log CE gradient wrt final hidden h is W^T p - W_y.
    mean=p@w; own=w[ids]; g_rep=(mean-own).square().sum(1)
    g_all=mean.square().sum(1)-2*(mean*w.mean(0)).sum(1)+w.square().sum()/v
    g_diff=(v*g_all-g_rep)/(v-1)
    # Independent literal enumeration of all possible gradients at the first position.
    g=(mean[0]-w).square().sum(1); keep=idx.new_tensor(range(v))!=ids[0]
    torch.testing.assert_close(g[~keep].mean(),g_rep[0]);torch.testing.assert_close(g[keep].mean(),g_diff[0])
    assert (g_diff>=0).all() and torch.isfinite(lp).all()
    return [t.mean().item() for t in (same.exp(),p.amax(1),b_rep,b_diff,g_rep,g_diff)]


@torch.no_grad()
def run():
    m=model.Inkling2Mini();m.init_weights(46211);m.eval();c=m.c;v=c['vocab']
    assert (v,c['hidden'],c['layers'])==(32768,1024,12)
    ids=torch.randperm(v-16,generator=torch.Generator().manual_seed(1024))[:64].view(1,-1)
    wrapper=model._M(m,None,'cpu',64).eval(); w=m.lm_head.weight
    results={}
    for arm in ('aligned','half','column'):
        if arm=='half': w.mul_(.5)
        if arm=='column': w.mul_(2);w.copy_(w.roll(1,1))
        z=wrapper.logits(ids)[0]; r=summary(z,w,ids[0]);results[arm]=r
        if arm=='aligned': aligned=z; assert abs(r[0]-.9590799642494201)<1e-10
        if arm=='half': torch.testing.assert_close(z,aligned*.5,rtol=0,atol=0); assert torch.equal(z.argmax(1),aligned.argmax(1))
        if arm=='column': assert abs(r[1]-.0012511438246619617)<1e-10
        print(arm,'p_visible, p_max, bits_repeat, bits_uniform_other, mean_squared_hidden_grad_repeat, mean_squared_hidden_grad_uniform_other:',*(f'{x:.9g}' for x in r))
    for arm in ('half','column'):
        ar,ad=results['aligned'][2:4]; br,bd=results[arm][2:4]; assert ar<br and ad>bd
        u=(ad-bd)/((br-ar)+(ad-bd)); assert 0<u<1 and abs(u*(br-ar)+(1-u)*(bd-ad))<1e-12
        print(f'break-even repeat fraction aligned vs {arm} under uniform-other model: {u:.8f}')

if __name__=='__main__': run()
