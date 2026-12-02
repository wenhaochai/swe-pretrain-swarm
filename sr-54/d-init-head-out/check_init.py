"""Projection initialization only: preserve one random draw and both divisors."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import textwrap

import torch

PACK=Path(__file__).resolve().parent.parent/'d-packed-mlp-abba'
sys.path.insert(0,str(PACK/'job'))
sys.path.insert(0,str(PACK))
import model as M
from smoke_test import CFG
import train


def candidate(reuse=False):
    assert hashlib.sha256((PACK/'job/model.py').read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
    src=textwrap.dedent(inspect.getsource(M.Inkling2Mini.init_weights)); local={}
    for old,new in [('self.embed.weight.copy_(z / D)','torch.div(z, D, out=self.embed.weight)'),('self.lm_head.weight.copy_(z / math.sqrt(D))','torch.div(z, math.sqrt(D), out=self.lm_head.weight)\n    del z')]:
        assert src.count(old)==1;src=src.replace(old,new)
    if reuse:
        first=src.index('    z = tn(self.embed.weight.shape)'); last=src.index('    del z',first)+len('    del z')
        src=src[:first]+'    z = self.embed.weight\n    nn.init.trunc_normal_(z, 0.0, 1.0, -3.0, 3.0, generator=g)\n    torch.div(z, math.sqrt(D), out=self.lm_head.weight)\n    z.div_(D)'+src[last:]
    exec(src,vars(M),local);return local['init_weights']


def fingerprint(m):
    h=hashlib.sha256()
    for name,t in m.state_dict().items():
        h.update(name.encode());h.update(t.detach().numpy())
    return h.hexdigest()


def phase(prof,path):
    prof.export_chrome_trace(str(path)); events=[r for r in json.loads(path.read_text())['traceEvents'] if r.get('name')=='[memory]' and r['args']['Device Type']==0]; assert events
    peak=live=0
    for r in sorted(events,key=lambda r:r['ts']):
        live+=r['args']['Bytes']; assert live>=0; peak=max(peak,live)
    assert live==0
    return peak


def small(cand,seed):
    cfg=dict(M.CONFIG,**CFG);models=[M.Inkling2Mini(cfg) for _ in range(2)]
    M.Inkling2Mini.init_weights(models[0],seed);cand(models[1],seed)
    assert all(m.embed.weight.data_ptr()!=m.lm_head.weight.data_ptr() for m in models)
    h0=[fingerprint(m) for m in models]; assert h0[0]==h0[1]
    ids=torch.randint(cfg['vocab']-2,(32,),generator=torch.Generator().manual_seed(seed+1)); ids[16]=cfg['vocab']-1
    cu=torch.tensor([0,17,32],dtype=torch.int32); w=torch.ones(32);w[-1]=0
    gradients=[]; losses=[]
    for m in models:
        opt=train.MuonH(m); h=m.hidden(ids,cu,32);g=torch.empty_like(m.lm_head.weight)
        loss=train.ChunkedCE.apply(h,m.lm_head.weight,ids.roll(-1),w,17,g);loss.backward();m.lm_head.weight.grad=g;losses.append(loss.item())
        token=hashlib.sha256()
        for p in m.parameters(): token.update(p.grad.numpy())
        gradients.append(token.hexdigest()); opt.step(.01,.004)
    h1=[fingerprint(m) for m in models];assert losses[0]==losses[1] and gradients[0]==gradients[1] and h1[0]==h1[1]
    return dict(seed=seed,initial=h0[0],loss=losses[0],grads=gradients[0],updated=h1[0])


def main(mode,out):
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(54); cand=candidate(mode.endswith('_reuse'))
    if mode in ('small','small_reuse'): rows=[small(cand,s) for s in (54,55)]
    elif mode in ('production','production_reuse'):
        m=M.Inkling2Mini(M.CONFIG);rows=[]
        with tempfile.TemporaryDirectory() as td:
            for arm in 'ABBA':
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
                    (M.Inkling2Mini.init_weights if arm=='A' else cand)(m,54)
                row=dict(arm=arm,peak=phase(prof,Path(td)/'trace.json'),state=fingerprint(m));rows.append(row);print(row,flush=True)
        assert rows[0]==rows[-1] and rows[1]==rows[2] and rows[0]['state']==rows[1]['state']
    else: raise ValueError(mode)
    with out.open('x') as f: json.dump(dict(mode=mode,torch=str(torch.__version__),rows=rows),f,indent=1)
    print(mode,'passed',flush=True)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(sys.argv[1],Path(sys.argv[2]))
