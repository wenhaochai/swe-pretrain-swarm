"""Exercise the actual optimizer step and reset on deterministic synthetic gradients."""
from pathlib import Path
import sys, hashlib, importlib.util, copy, math
import torch
from torch import nn

assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
torch.set_num_threads(1)
D=Path(__file__).resolve().parent
base=D.parent/'inkling2-hydra-preflightfix46/optim_zero1.py'
assert hashlib.sha256(base.read_bytes()).hexdigest()=='ae7ede4152f65b120f1485c39dd72f5ef464d8f770922a61fff2ec8ef01de36a'
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod.ShardedInklingMuonH

class Fixture(nn.Module):
    def __init__(self,memory):
        super().__init__(); self.norm=nn.Parameter(torch.ones(8)); self.embed=nn.Embedding(27,8); self.lm_head=nn.Linear(8,27,bias=False); self.layers=nn.ModuleList([nn.Linear(8,12),nn.Linear(12,8)])
        if memory:
            self.memory=nn.Module(); self.memory.tables=nn.ModuleList([nn.Embedding(11,4),nn.Embedding(13,4)]);self.memory.ngram_proj=nn.Linear(8,8,bias=False)

@torch.no_grad()
def verify(memory,decay):
    torch.manual_seed(46260); a=Fixture(memory); b=copy.deepcopy(a); base_opt=load(base,'base')(a,emb_wd=decay); opt=load(D/'optim_zero1.py','candidate')(b,emb_wd=decay); nstep=0; clipped=0
    def assert_layout():
        def pos(model,o):
            names={id(p):n for n,p in model.named_parameters()}; flat=[(names[id(p)],p.grad.storage_offset(),tuple(p.shape)) for p in o.adam_params]; slices=[(t.storage_offset(),t.numel()) for t in o._adam_clip_slices];return flat,slices
        assert pos(a,base_opt)==pos(b,opt)
        ps=[p for g in opt.adam.param_groups for p in g['params']]; assert len(ps)==len(set(map(id,ps))) and set(map(id,ps))==set(map(id,opt.adam_params)); assert all(p.grad is v for p,v in zip(opt.adam_params,opt._adam_flat_views))
    for epoch in range(2):
        if epoch:
            # Preflight resets the model and optimizer before real training.
            b.load_state_dict(a.state_dict()); opt.reset_from_model(); base_opt.reset_from_model(); assert not opt.adam.state and not base_opt.adam.state
        assert_layout(); g0=a.norm.clone(); g1=b.norm.clone(); assert torch.equal(g0,g1)
        for t,lr in enumerate([0.,.004,.003,.001],1):
            nstep+=1; head=torch.randn_like(a.lm_head.weight); base_opt.zero_grads();opt.zero_grads();
            for (n,p),(k,q) in zip(a.named_parameters(),b.named_parameters(),strict=True):
                assert n==k
                if n=='lm_head.weight':continue
                grad=torch.randn_like(p)*(.002 if t%2 else 2.)
                for v in (p,q):
                    if v.grad is None:v.grad=grad.clone()
                    else:v.grad.copy_(grad)
            before=(a.norm.clone(),b.norm.clone()); st=base_opt.step(.01,lr,head,[],batch_mult=t/2); sn=opt.step(.01,lr,head,[],batch_mult=t/2); clipped+=int(sn['gnorm_adam']>1)
            assert st.keys()==sn.keys() and all(torch.equal(st[k],sn[k]) for k in st)
            assert torch.equal(base_opt.adam_flat_buf,opt.adam_flat_buf) and torch.equal(base_opt.head_sh,opt.head_sh)
            for (n,p),(_,q) in zip(a.named_parameters(),b.named_parameters(),strict=True):
                if n!='norm': assert torch.equal(p,q),n
                if p in base_opt.adam.state:
                    assert all(torch.equal(v,opt.adam.state[q][k]) for k,v in base_opt.adam.state[p].items())
            for g in opt.adam.param_groups:
                for p in g['params']:
                    if p is b.norm: assert g['lr']==2*lr and g['weight_decay']==0
                    elif memory and p is b.memory.ngram_proj.weight: assert g['lr']==lr*.5/math.sqrt(8)
                    else: assert g['lr']==lr
            torch.testing.assert_close(b.norm-before[1],2*(a.norm-before[0]),atol=2e-7,rtol=0); torch.testing.assert_close(b.norm-g1,2*(a.norm-g0),atol=5e-7,rtol=0)
        assert not torch.equal(a.norm,b.norm)
    assert clipped==4; print(f'memory={memory} embedding_decay={decay} steps={nstep} clipped_rest={clipped}: flat layout, rates, moments, reset and gain increments verified')
if __name__=='__main__':
    for mem in (False,True):
        for wd in (0.,.01):verify(mem,wd)
