"""Audit looked-up rows on synthetic boundaries and report 2x2 lag contrasts."""
import ast, hashlib, json, sys, types
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

root=Path(__file__).resolve().parent
reference, stage=map(Path,sys.argv[1:3]); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(reference)=='245a007ab662c378bd002b0823db133f6f72df96bca59c1bb1e1e2fa28dcf66e'
assert sha(stage)=='30630ff31888744af4c212497032896e87a0b02d3fa6ead4208c00659195799a'
def defs(p,names,ns):
    nodes=[z for z in ast.parse(p.read_bytes()).body if getattr(z,'name',None) in names or (isinstance(z,ast.Assign) and getattr(z.targets[0],'id',None) in names)]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns)
mb=types.SimpleNamespace(unweighted_rms_norm_f32=lambda z,eps:z*(eps+z.square().mean(-1,keepdim=True)).rsqrt()); ns=dict(torch=torch,nn=nn,F=F,MB=mb)
defs(stage,{'HYDRA_MULTIPLIERS','_largest_prime_at_most','EosHydraNgramMemory'},ns);ns['s']=types.SimpleNamespace(**ns);defs(root/'run.py',{'SelectLag'},ns)
torch.set_num_threads(1); torch.manual_seed(1705)
x=torch.tensor([25,12,257,23,22,21,20,257,257,4,3,2]);seg=torch.tensor([0,0,0,1,1,1,2,2,3,4,4,4]);old=ns['EosHydraNgramMemory'](258,8,rows=4096,ngram_dim=80); new=ns['SelectLag'](258,8,rows=4096,ngram_dim=80);new.load_state_dict(old.state_dict());
for keep in [(),(1,),(2,),(1,2)]:
    new.keep=keep;got=[];hooks=[t.register_forward_pre_hook(lambda _,a:got.append(a[0].tolist())) for t in new.tables];v=new(x,seg,torch.float32)
    for hook in hooks:hook.remove()
    for h,mult in enumerate(ns['HYDRA_MULTIPLIERS'][:4]):
        def lag(j,k):return int(x[j-k]) if k in keep and j>=k and seg[j]==seg[j-k] else 258
        expect=[(int(t)*mult[0]+(1+lag(j,1))*mult[1]+(0 if h<2 else (1+lag(j,2))*mult[2]))%new.sizes[h] for j,t in enumerate(x)]
        assert got[h]==expect
    if len(keep) in (0,2):assert torch.equal(v,old(x,seg if keep else torch.arange(len(x)),torch.float32))
print('Synthetic rows and endpoint forward checks passed.')
if len(sys.argv)>3:
    r=json.loads(Path(sys.argv[3]).read_bytes());ref=json.loads(reference.read_bytes()); assert r['seconds']>0 and r['script_sha256']==sha(root/'run.py') and r['stage_sha256']==sha(stage) and r['reference_sha256']==sha(reference)
    for key in ('fit_repos','test_repos','fit_windows','test_windows','test_argument_bytes','steps','batch','context','seeds','excluded_prefix_repos'):assert r[key]==ref[key]
    den=sum(r['per_repo_bytes']);assert len(r['per_repo_bytes'])==16 and den==9059
    for seed in r['seeds']:
        cells={**ref['runs'][str(seed)],**r['runs'][str(seed)]};print('seed',seed)
        for k in ('unigram','near','far','full'):
            v=cells[k];assert len(v['per_repo_bits'])==16 and abs(sum(v['per_repo_bits'])-v['bits'])<1e-8 and abs(v['bits']/den-v['bpb'])<1e-10
            assert (v['table_params'],v['proj_params'])==(653440,5120)
            print(k,v['bpb'],v.get('visited_rows'))
        for a,b in [('near','unigram'),('far','unigram'),('full','near'),('full','far'),('near','far')]:
            d=[u-v for u,v in zip(cells[a]['per_repo_bits'],cells[b]['per_repo_bits'])];print(a,'minus',b,sum(d)/den,'wins',sum(z<0 for z in d))
