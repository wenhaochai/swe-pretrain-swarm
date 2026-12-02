"""Compare complete pre-staged vs native strict state_dict restore (research only)."""
import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, '/task')
from nanotb.score import load_model


def parent(model, sd):
    model.load_state_dict({k: v.to(device='cpu', dtype=model.state_dict()[k].dtype) for k,v in sd.items()})


def candidate(model, sd):
    model.load_state_dict(sd, strict=True)


def check_equal(a,b):
    sa,sb=a.state_dict(),b.state_dict(); assert sa.keys()==sb.keys()
    for k in sa: assert sa[k].dtype==sb[k].dtype and torch.equal(sa[k],sb[k]),k


def normalized(avg,raw):
    tree=ast.parse((HERE/'recipe/train.py').read_text()); fn,=[n for n in tree.body if getattr(n,'name',None)=='_build_norm_swa_state_dict']
    env={'torch':torch}; exec(compile(ast.Module(body=[fn],type_ignores=[]),'<norm_swa>','exec'),env)
    return env[fn.name](avg,raw)


def run(path):
    torch.set_num_threads(1); g=torch.Generator().manual_seed(196)
    p,q=[load_model(str(HERE/'recipe'),str(path),'cpu') for _ in range(2)]; a,b=p.model,q.model
    raw={k:v.clone() for k,v in a.state_dict().items()}; avg={k:v+torch.randn(v.shape,generator=g)*.002 for k,v in raw.items()}
    norm=normalized(avg,raw); ids=torch.tensor([p.tokenize('echo abc')]); states={'raw':raw,'plain':avg,'norm':norm}
    assert torch.equal(norm['embed.weight'],avg['embed.weight']) and any(not torch.equal(norm[k],v) for k,v in avg.items())
    pointers=[v.data_ptr() for v in b.parameters()]; counts=Counter()
    h1=a.register_state_dict_pre_hook(lambda *args: counts.update(['parent'])); h2=b.register_state_dict_pre_hook(lambda *args: counts.update(['candidate']))
    stage_counts={}; times={'parent':[],'candidate':[]}; logit_hashes={}
    for name in ('plain','norm','raw','norm','plain'):
        sd=states[name]; counts.clear();t=time.perf_counter();parent(a,sd);times['parent'].append(time.perf_counter()-t)
        t=time.perf_counter();candidate(b,sd);times['candidate'].append(time.perf_counter()-t); stage_counts=dict(counts)
        assert counts['parent']==len(sd) and counts['candidate']==0;check_equal(a,b)
        assert pointers==[v.data_ptr() for v in b.parameters()]; pa=p.logits(ids);pb=q.logits(ids);assert torch.equal(pa,pb) and torch.isfinite(pa).all()
        logit_hashes[name]=hashlib.sha256(memoryview(pb.numpy()).cast('B')).hexdigest()
    h1.remove();h2.remove(); assert len(set(logit_hashes.values()))==3
    # Model casts or cross-device copies must target destination tensors, not rebind them.
    for typ in (torch.bfloat16,torch.float32):
        a=torch.nn.Linear(9,7).to(typ); b=torch.nn.Linear(9,7).to(typ); sd={k:torch.randn(v.shape,generator=g,dtype=torch.float64) for k,v in a.state_dict().items()};parent(a,sd);candidate(b,sd);check_equal(a,b)
        try:candidate(b,{'weight':sd['weight']})
        except RuntimeError:pass
        else:raise AssertionError('missing bias accepted')
    return dict(state_entries=len(raw),root_state_dict_enumerations_per_restore={'parent':stage_counts['parent'],'candidate':0},
                scratch_checkpoint_cpu_logits_sha256=logit_hashes,fp32_bf16_destination_parity=True,
                preserved_parameter_storage=True,median_restore_seconds={k:statistics.median(v) for k,v in times.items()},seconds=times,
                torch_version=str(torch.__version__),cpu_only=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('checkpoint',type=Path);ap.add_argument('result',type=Path);a=ap.parse_args(); assert not a.result.exists();r=run(a.checkpoint)
    with a.result.open('x') as f:json.dump(r,f,indent=2);f.write('\n')
    print(json.dumps(r))
