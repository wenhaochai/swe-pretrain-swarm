"""CPU dry accounting: production hash dimensions, tiny trunk, actual optimizer groups."""
import hashlib,json,os,sys
from pathlib import Path
src=Path('/workspace/inkling2-hydra-source-final'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
assert sha(src/'model.py')=='1c9ce67b824bb649a9a05e2a9e3075905c198358d0ddd2b4fcfc202ae1466456' and sha(src/'optim_zero1.py')=='ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a'; os.environ['CUDA_VISIBLE_DEVICES']='';sys.path.insert(0,str(src))
import torch,model,optim_zero1
torch.set_num_threads(1); cfg=dict(vocab=265,bos_id=258,eos_id=259,layers=2,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=16,d_rel=8,rel_extent=32,sliding_window_size=32,seq_len=48); rows={}
for mode in ('learned','fixed'):
    m=model.Inkling2Mini(cfg); m.init_weights(46213); tables=list(m.memory.tables.parameters()); before=[p.detach().clone() for p in tables]; proj=m.memory.ngram_proj.weight
    if mode=='fixed': m.memory.tables.requires_grad_(False)
    opt=optim_zero1.ShardedInklingMuonH(m,rank=0,world=1); assert all((p.grad is not None)==(mode=='learned') for p in tables); assert any(q is proj for q in opt.adam_params); n=sum(p.numel() for p in tables)
    # Exercise the actual Adam groups with synthetic nonzero gradients; not a full optimizer or training step.
    for group in opt.adam.param_groups: group['lr']=.001*group['lr_scale']
    for q in opt.adam_params: q.grad.fill_(1.)
    opt.adam.step(); assert bool(proj.count_nonzero()) and all(torch.equal(p,b)==(mode=='fixed') for p,b in zip(tables,before)); moments=sum(q.numel()*q.element_size() for p in opt.adam_params for k,q in opt.adam.state[p].items() if k in ('exp_avg','exp_avg_sq'))
    rows[mode]=dict(table_shapes=[list(p.shape) for p in tables],table_elements=n,flat_grad_bytes=opt.adam_flat_buf.numel()*opt.adam_flat_buf.element_size(),moment_bytes=moments)
assert rows['learned']['table_shapes']==rows['fixed']['table_shapes']; n=rows['fixed']['table_elements']; assert rows['learned']['flat_grad_bytes']-rows['fixed']['flat_grad_bytes']==4*n and rows['learned']['moment_bytes']-rows['fixed']['moment_bytes']==8*n
print(json.dumps(rows,indent=2)); print('Omitted on each rank: gradient payload',4*n,'bytes, Adam first+second moments',8*n,'bytes. Table weights retained.')
