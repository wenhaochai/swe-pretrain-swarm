"""Test storage precision across the real scorer on synthetic token IDs only."""
import hashlib
import inspect
import json
from pathlib import Path
import sys
import tempfile
import textwrap
from types import SimpleNamespace, MethodType

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'d-score-direct-cast'))
from check import PACK, setup_model, CFG, BOS, EOS, alloc
sys.path.append('/task')
from nanotb import bpb


def main(out):
    M=setup_model(); torch.manual_seed(54)
    model_sha=hashlib.sha256((PACK/'job/model.py').read_bytes()).hexdigest()
    assert model_sha=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
    src=textwrap.dedent(inspect.getsource(M._M.logits))
    for before,after in [('dtype=torch.float32','dtype=torch.bfloat16'),('(h[i:i + 4096] @ W.t()).float()','h[i:i + 4096] @ W.t()')]:
        assert src.count(before)==1; src=src.replace(before,after)
    env=dict(vars(M)); exec(src,env)
    def arms(model,ctx):
        a,b=[M._M(model,None,torch.device('cpu'),ctx) for _ in range(2)]
        b.logits=MethodType(env['logits'],b); return a,b
    m=M.Inkling2Mini(dict(M.CONFIG,**CFG)); m.init_weights(54); m.eval()
    a,b=arms(m,32); ids=torch.randint(1,BOS,(83,)).tolist();ids[:2]=[BOS,EOS]
    short=[]
    for n in [0,1,2,31,32,33,83]:
        if n:
            x=torch.tensor([ids[:min(n,32)] ]); y=a.logits(x); z=b.logits(x)
            assert y.dtype==torch.float32 and z.dtype==torch.bfloat16 and torch.equal(y.view(torch.int32),z.float().view(torch.int32))
        bits=[bpb.token_bits(v,ids[:n],'cpu') for v in (a,b)]
        assert np.array_equal(bits[0].view(np.uint64),bits[1].view(np.uint64))
        short.append(n)
    checks=[]
    for v in (a,b):
        pre=bpb.stateless_probe_init(v,ids,'cpu'); bpb.token_bits(v,ids[::-1],'cpu'); st=bpb.stateless_probe_check(v,pre,'cpu');ca=bpb.causal_check(v,ids,'cpu'); checks.append([st,ca]); assert st['ok'] and ca['ok']
    assert checks[0]==checks[1]
    # Fixed token-wise synthetic hidden layer, but real projection and entire token_bits pipeline.
    n,v,d=8193,2048,64; table=torch.randn(v,d).bfloat16(); weight=torch.randn(v,d)
    a,b=arms(SimpleNamespace(lm_head=SimpleNamespace(weight=weight),hidden=lambda ids,*args,**kw:table[ids]),n)
    ids=torch.randint(0,v,(n+257,)).tolist(); rows=[]
    with tempfile.TemporaryDirectory() as td:
        for arm in 'ABBA':
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
                bits=bpb.token_bits(a if arm=='A' else b,ids,'cpu')
            row=alloc(prof,Path(td)/'trace.json'); assert np.isnan(bits[0]) and np.isfinite(bits[1:]).all()
            rows.append(dict(arm=arm,sha=hashlib.sha256(bits.tobytes()).hexdigest(),**row)); print(rows[-1],flush=True)
    assert rows[0]==rows[3] and rows[1]==rows[2] and rows[0]['sha']==rows[1]['sha']
    report=dict(torch=str(torch.__version__),model_sha=model_sha,scorer_sha=hashlib.sha256(Path(bpb.__file__).read_bytes()).hexdigest(),full_model_lengths=short,probes=checks[1],synthetic_projection=dict(n=n,v=v,d=d,tokens=len(ids),plan=bpb.plan(len(ids),n,None,ids[0]),allocator=rows))
    with out.open('x') as f: json.dump(report,f,indent=1)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('requires assertions')
    main(Path(sys.argv[1]))
