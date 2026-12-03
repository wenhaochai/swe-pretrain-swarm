"""Fit the args8-only Inkling control with a causal, norm-preserving output filter."""
import hashlib,json,os,sys,shutil
from pathlib import Path
base=Path(__file__).resolve().parent.parent
screen=base/'inkling2-eb-bigram'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(screen/'screen.py')=='b403c774e7cb644254687ed17da6d10c462c3b32b0fe645e3fa41ac2e45f8aed'
assert sha(base/'independent-bpe-d64-transfer/proxy.py')=='f660b67cfdfd011efd29283c29cd034dcb9cfe740c78590401eb765d05c909cd'
sys.path.insert(0,str(screen));import screen as S
import torch
import numpy as np


def mix(h,cu):
    a=h.float();prev=torch.cat((a[:1],a[:-1]));delta=a-prev
    start=torch.zeros(len(h),dtype=torch.bool,device=h.device);start[cu[:-1].long()]=True
    u=a+.25*delta
    scale=(a.square().sum(-1,keepdim=True)/u.square().sum(-1,keepdim=True).clamp_min(1e-12)).sqrt()
    return torch.where(start[:,None],a,u*scale).to(h.dtype)


def test():
    torch.manual_seed(49);h=torch.randn(16,8,requires_grad=True);cu=torch.tensor([0,1,9,16]);z=mix(h,cu);assert torch.equal(z[[0,1,9]],h[[0,1,9]])
    torch.testing.assert_close(z.norm(dim=1),h.norm(dim=1));h2=h.detach().clone();h2[5:]+=1;assert torch.equal(z[:5],mix(h2,cu)[:5]);h2=h.detach().clone();h2[:9]*=2;assert torch.equal(z[9:],mix(h2,cu)[9:]);z[9:].sum().backward();assert torch.isfinite(h.grad).all() and not h.grad[:9].any()


def run(src,out,seed):
    inp=src/'inputs.json';control=src/f's{seed}t0.json';assert sha(inp)=='310cc1f9fb8a0a2123ee9d0f8275afdd47dc6426ee048d670e4f7adb83772925'
    assert sha(control)==('fc3662ab0b171f9c0a07a79e64f18932cd280d32fcf175d13a828b65b6034b91','0a67e2bcc58455c35319d00a4a860776604f0999b8ff9c58452c3d15d1d3efb5')[seed]
    out.mkdir(parents=True,exist_ok=False);os.symlink(inp.resolve(),out/'inputs.json');os.symlink((src/'data.npz').resolve(),out/'data.npz');cls=S.proxy.IM.Inkling2Mini;hidden=cls.hidden
    def readout(self,ids,cu,*args,**kwargs):return mix(hidden(self,ids,cu,*args,**kwargs),cu)
    cls.hidden=readout
    try:S.arm(out,seed,0) # no bigram table; neural filter is the only change
    finally:cls.hidden=hidden
    c,t=[json.loads(p.read_text()) for p in (control,out/control.name)];assert c['init']==t['init'] and c['rows']==t['rows'];v=np.array([c['bits'],t['bits']]);assert np.isfinite(v).all();nb=np.array(json.loads(inp.read_text())['layout'])[:,0];pair=v.sum(1)/nb.sum()
    result=dict(seed=seed,baseline=float(pair[0]),treatment=float(pair[1]),delta=float(pair[1]-pair[0]),wins=int((v[1]<v[0]).sum()),bytes=int(nb.sum()))
    S.save(out/'comparison.json',result);print(json.dumps(result),flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);test()
    if len(sys.argv)>1:run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
