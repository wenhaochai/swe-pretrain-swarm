"""Compare both local submission archives, then probe the verified candidate source."""
import hashlib, math, os, sys, tarfile
from pathlib import Path
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
parent,candidate,src=map(Path,sys.argv[1:]); names=set('atomic_tagger.py budget.json cuda_kernels.py inkling_attn_fused.py inkling_attnres.py inkling_sconv.py model.py optim_zero1.py source_bytes.py train.py'.split())

def contents(path,pin):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==pin
    with tarfile.open(path,'r:gz') as t:
        members=t.getmembers(); assert len(members)==len(names) and {m.name for m in members}==names and all(m.isfile() and m.size<2**20 for m in members)
        return {m.name:t.extractfile(m).read() for m in members}
a=contents(parent,'90b8cc535eefa0595e1bece19d7c65835f1ea0f1331b57912419b990b921f8b5'); b=contents(candidate,'1af0d15ee50ed581aad6d4082e2559bfbefbd86d75a274636159e59f48193e9b')
assert {k for k in names if a[k]!=b[k]}=={'optim_zero1.py'}
old=b'"params": [proj], "lr": 0.0, "lr_scale": 0.5 / math.sqrt(proj.shape[1])'; new=b'"params": [proj], "lr": 0.0, "lr_scale": 1.0'
assert a['optim_zero1.py'].count(old)==1 and a['optim_zero1.py'].replace(old,new)==b['optim_zero1.py']
assert all((src/k).read_bytes()==b[k] for k in names)
os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(src))
import torch, model, optim_zero1
torch.set_num_threads(1); cfg=dict(vocab=265,bos_id=258,eos_id=259,layers=2,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=16,d_rel=8,rel_extent=32,sliding_window_size=32,seq_len=48)
m=model.Inkling2Mini(cfg); m.init_weights(46213); mem=m.memory; opt=optim_zero1.ShardedInklingMuonH(m,rank=0,world=1); p=mem.ngram_proj.weight
pg=[g for g in opt.adam.param_groups if any(q is p for q in g['params'])]; assert len(pg)==1 and pg[0]['lr_scale']==1. and len(pg[0]['params'])==1
for group in opt.adam.param_groups: group['lr']=.002*group['lr_scale']
t=torch.arange(32); x=((t*47+5)%257)[None]; x[:,15]=259; target=torch.cos(t[:,None]*.3+torch.arange(32)*.7)
def f(y):
    cu,_=model.doc_boundaries(y,eos_id=259); _,_,_,a,b,_=model.build_doc_meta(cu,y.numel(),8192,.1); return mem(y.flatten(),a,b,torch.bfloat16).float()
for i in range(2):
    opt.adam.zero_grad(set_to_none=True); z=f(x); (z-target).square().mean().backward(); norm=sum(float(q.grad.square().sum()) for q in mem.tables.parameters())**.5
    assert p.grad.norm()>0 and (norm==0)==(i==0) and bool(z.count_nonzero())==(i!=0); print(i,'source RMS',float(z.detach().square().mean().sqrt()),'table gradient norm',norm); opt.adam.step()
with torch.no_grad():
    z=f(x); y=x.clone();y[:,20:]=33; assert torch.equal(z[:20],f(y)[:20]);y=x.clone();y[:,:15]=17; assert torch.equal(z[16:],f(y)[16:]) and torch.equal(z,f(x))
print('Single multiplier delta, unchanged nine members, trainable tables and causal synthetic memory probe verified.')
