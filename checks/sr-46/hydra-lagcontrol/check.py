"""Confirm the ablation's actual ID lookups and reconstruct paired score differences."""
import ast
import hashlib
import json
from pathlib import Path
import sys
import types

import torch
from torch import nn
import torch.nn.functional as F

path, archive, stage, runner = map(Path, sys.argv[1:])
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

def load_defs(path,names,ns):
    nodes=[n for n in ast.parse(path.read_bytes()).body if getattr(n,'name',None) in names or (isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in names)]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)

r,ref=[json.loads(p.read_bytes()) for p in (path,archive)]
assert r['stage_sha256']==sha(stage) and r['script_sha256']==sha(runner) and r['reference_sha256']==sha(archive)
assert r['seconds']>0 and r['excluded_prefix_repos']==512 and r['test_argument_bytes']==9059
ns=dict(torch=torch,nn=nn,F=F,MB=types.SimpleNamespace(unweighted_rms_norm_f32=lambda x,eps:x*(x.square().mean(-1,keepdim=True)+eps).rsqrt()))
load_defs(stage,{'HYDRA_MULTIPLIERS','_largest_prime_at_most','EosHydraNgramMemory'},ns);ns['s']=types.SimpleNamespace(EosHydraNgramMemory=ns['EosHydraNgramMemory']);load_defs(runner,{'NoLag'},ns)
ids=torch.tensor([31,32,33,257,50,32,33,34,33,32]);seg=torch.tensor([0,0,0,0,1,1,1,1,1,1]);pad=258
for nolag in [False,True]:
    m=ns['NoLag' if nolag else 'EosHydraNgramMemory'](258,32,rows=4096,ngram_dim=80);got=[]
    for t in m.tables:t.register_forward_pre_hook(lambda _,a:got.append(a[0].tolist()))
    m(ids,seg,torch.float32);assert len(got)==4
    for h,(v,size,mult) in enumerate(zip(got,m.sizes,ns['HYDRA_MULTIPLIERS'])):
        for j,token in enumerate(ids.tolist()):
            lag=lambda k: int(ids[j-k]) if not nolag and j>=k and seg[j]==seg[j-k] else pad
            key=token*mult[0]+(1+lag(1))*mult[1]+((1+lag(2))*mult[2] if h>=2 else 0);assert v[j]==key%size
for seed in r['seeds']:
    cell=r['runs'][str(seed)];a,b=cell['full'],cell['unigram'];assert a==ref['runs'][str(seed)]['4096x160']
    for v in (a,b):assert len(v['per_repo_bits'])==16 and abs(sum(v['per_repo_bits'])/9059-v['bpb'])<1e-10
    ds=[y-x for x,y in zip(a['per_repo_bits'],b['per_repo_bits'])];assert abs(sum(ds)/9059-cell['delta'])<1e-10 and sum(d<0 for d in ds)==cell['unigram_repo_wins']
    print(seed,a['bpb'],b['bpb'],cell['delta'],cell['unigram_repo_wins'])
