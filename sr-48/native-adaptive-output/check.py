"""Compare routed CE with full-vocabulary autograd, and reload the production scorer."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import numpy as np
import torch
here=Path(__file__).resolve().parent
sys.path[:0]=[str(here/'recipe'),'/task']
import adaptive as A
import model as M
from tokenizers import Tokenizer


def verify():
    torch.set_num_threads(1); torch.manual_seed(0); rg=np.random.default_rng(123)
    V,D,S,B=37,8,9,6
    ix,b,ng=A.layout(rg.integers(0,900,size=V),S,B); root=S+ng
    h=torch.randn(31,D,requires_grad=True); w=torch.randn(V+ng,D,requires_grad=True)
    for kind in ('mixed','all_head','tail_only','masked'):
        if kind=='mixed': target=torch.randint(V,(31,))
        elif kind=='tail_only': target=ix.argsort()[S+torch.arange(31)%(V-S)]
        else: target=ix.argsort()[torch.arange(31)%S]
        mask=torch.ones(31); mask[::4]=0
        if kind=='masked':mask.zero_()
        lp=A.log_probs(h,w,b,ix,S,B);torch.testing.assert_close(lp.logsumexp(-1),torch.zeros(len(h)),rtol=0,atol=5e-7)
        ref=-(lp.gather(1,target[:,None]).squeeze(1)*mask).sum()/mask.sum().clamp_min(1.)
        dh,dw=torch.autograd.grad(ref,(h,w)); gw=torch.empty_like(w)
        loss=A.RoutedCE.apply(h,w,target,mask,5,gw,b,ix,S,B); g,=torch.autograd.grad(loss,h)
        torch.testing.assert_close(loss,ref,atol=3e-6,rtol=3e-6)
        torch.testing.assert_close(g,dh,atol=2e-7,rtol=1e-5); torch.testing.assert_close(gw,dw,atol=2e-7,rtol=1e-5)
    cfg=dict(M.CONFIG,hidden=16,inter=32,layers=2,heads=2,kv_heads=2,head_dim=8)
    ck=M.Qwen3(cfg); ck.configure(rg.integers(0,1000,size=cfg['vocab'])); ck.init_weights(0)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);torch.save(ck.state_dict(),root/'model.pt');(root/'config.json').write_text(json.dumps({'model':cfg}));shutil.copy('/data/tokenizer/tokenizer.json',root/'tokenizer.json');m=M.load(root,'cpu'); text='hi 🧪\n<tool_call>{"x":3}</tool_call>';ids=m.tokenize(text); assert m.detokenize(ids)==text
        x=torch.tensor(ids)[None];a=m.logits(x); assert a.isfinite().all() and a.shape==(1,len(ids),cfg['vocab']); assert a.logsumexp(-1).abs().max()<2e-6
        y=x.clone(); y[:,6:]=19;b2=m.logits(y);assert torch.equal(a[:,:6],b2[:,:6]) and torch.equal(a,m.logits(x))
    print('four CE regimes: normalized dense/routed loss and both gradients match; checkpoint, roundtrip, causal and reset passed')

if __name__=='__main__':verify()
