"""Check causal source activation under the production read/Adam groups on synthetic data."""
import hashlib,json,math,os,sys
from pathlib import Path
src=Path('/workspace/inkling2-hydra-source-final'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sha(src/'model.py')=='1c9ce67b824bb649a9a05e2a9e3075905c198358d0ddd2b4fcfc202ae1466456' and sha(src/'optim_zero1.py')=='ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a';os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(src))
import torch,model,optim_zero1
torch.set_num_threads(1); cfg=dict(vocab=265,bos_id=258,eos_id=259,layers=2,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=16,d_rel=8,rel_extent=32,sliding_window_size=32,seq_len=48); t=torch.arange(32); seq=((t*47+5)%257)[None];seq[:,15]=259;tar=torch.cos(t[:,None]*.3+torch.arange(32)*.7); out={}
for mode in ('unit','scaled'):
    m=model.Inkling2Mini(cfg); m.init_weights(46213); s=m.memory; opt=optim_zero1.ShardedInklingMuonH(m,rank=0,world=1); proj=s.ngram_proj.weight; tables=list(s.tables.parameters()); g=next(g for g in opt.adam.param_groups if any(p is proj for p in g['params'])); assert g['lr_scale']==.5/math.sqrt(160) and all(any(p is q for gg in opt.adam.param_groups if gg['lr_scale']==1. for q in gg['params']) for p in tables)
    for gg in opt.adam.param_groups: gg['lr']=.002*(1 if gg is g and mode=='unit' else gg['lr_scale'])
    def mem(xx):
        cu,_=model.doc_boundaries(xx,eos_id=259); _,_,_,a,b,_=model.build_doc_meta(cu,xx.numel(),8192,.1); return s(xx.flatten(),a,b,torch.bfloat16).float()
    cells=[]
    for step in range(3):
        opt.adam.zero_grad(set_to_none=True); z=mem(seq); ((z-tar).square().mean()).backward(); pg=proj.grad.norm().item(); tg=sum(float(p.grad.square().sum()) for p in tables)**.5; assert pg>0 and ((tg==0)==(step==0)); cells.append(dict(source_rms=z.detach().square().mean().sqrt().item(),projection_grad_norm=pg,table_grad_norm=tg)); opt.adam.step()
    with torch.no_grad():
        z=mem(seq); alt=seq.clone();alt[:,20:]=33;assert torch.equal(z[:20],mem(alt)[:20]); alt=seq.clone();alt[:,:15]=17;assert torch.equal(z[16:],mem(alt)[16:]); assert torch.equal(z,mem(seq))
    out[mode]=cells
assert out['unit'][0]==out['scaled'][0] and out['unit'][0]['source_rms']==0;print(json.dumps(out,indent=2,allow_nan=False)); print('Verified nonzero first projection gradient, zero first table gradient, and nonzero second table gradient in both arms.')
