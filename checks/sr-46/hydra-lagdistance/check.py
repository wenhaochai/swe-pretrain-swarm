"""Check masked scalar keys, exact replay of far arm, and per-repo bit differences."""
import hashlib,json,sys,types,ast
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

root=Path(__file__).resolve().parent
p,q,stage=map(Path,sys.argv[1:4]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();r=json.loads(p.read_bytes()); ref=json.loads(q.read_bytes());assert r['seconds']>0 and ref['seconds']>0
assert r['script_sha256']==sha(root/'run.py') and r['stage_sha256']==sha(stage) and r['reference_sha256']==ref['reference_sha256']
for k in ('stage_sha256','seeds','per_repo_bytes','fit_repos','fit_windows','test_repos','test_windows','context','steps','batch','test_argument_bytes','excluded_prefix_repos'):assert r[k]==ref[k]
assert (len(r['per_repo_bytes']),sum(r['per_repo_bytes']))==(16,9059)
# Load only definitions. No corpus is needed to verify the stored measurements.
s=types.SimpleNamespace();env=dict(torch=torch,nn=nn,F=F,MB=types.SimpleNamespace(unweighted_rms_norm_f32=lambda z,e:z*torch.rsqrt(z.square().mean(-1,keepdim=True)+e)))
for f,names in [(stage,['HYDRA_MULTIPLIERS','_largest_prime_at_most','EosHydraNgramMemory']),(root/'run.py',['SelectLag'])]:
    nodes=[n for n in ast.parse(f.read_bytes()).body if getattr(n,'name',None) in names or isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in names];exec(compile(ast.Module(body=nodes,type_ignores=[]),str(f),'exec'),env);s.__dict__.update(env);env['s']=s
torch.set_num_threads(1);ids=torch.tensor([13,257,7,8,9,10,11,12,13,257,257,4]);seg=torch.tensor([0,0,1,1,1,2,2,2,2,2,3,4]);m=env['SelectLag'](258,8,rows=4096,ngram_dim=80)
for distance in [1,2]:
    m.distance=distance;got=[];hooks=[t.register_forward_pre_hook(lambda _,a:got.append(a[0].tolist())) for t in m.tables];m(ids,seg,torch.float32)
    for h in hooks:h.remove()
    for i,(head,size,mu) in enumerate(zip(got,m.sizes,s.HYDRA_MULTIPLIERS)):
        for t in range(len(ids)):
            lag=int(ids[t-distance]) if t>=distance and seg[t]==seg[t-distance] else 258
            assert head[t]==(int(ids[t])*mu[0]+259*mu[1]+((lag+1)*mu[2] if i>=2 else 0))%size
for seed in r['seeds']:
    c=r['runs'][str(seed)];a,b=c['near_in_far_slot'],c['far_replay']; assert b==ref['runs'][str(seed)]['far']
    for v in [a,b]:assert v['table_params']==653440 and v['proj_params']==5120 and len(v['per_repo_bits'])==16 and abs(sum(v['per_repo_bits'])/9059-v['bpb'])<1e-10
    assert a['visited_rows'][:2]==b['visited_rows'][:2];ds=[x-y for x,y in zip(a['per_repo_bits'],b['per_repo_bits'])];print(seed,a['bpb'],b['bpb'],sum(ds)/9059,sum(x<0 for x in ds),a['visited_rows'],b['visited_rows'])
