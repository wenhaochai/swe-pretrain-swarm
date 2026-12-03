"""Training-only output-row scaling after moment normalization, before AdamH retraction."""
from pathlib import Path
import hashlib,json,math,sys
here=Path(__file__).resolve().parent
parent=here.parent/'inkling2-eb-bigram'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(parent/'screen.py')=='b403c774e7cb644254687ed17da6d10c462c3b32b0fe645e3fa41ac2e45f8aed'
sys.path.insert(0,str(parent));import screen as S
import torch
import numpy as np
IT=S.proxy.IT
assert sha(Path(IT.__file__))=='cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5'


def multipliers(logp):
    return ((logp+math.log(len(logp)))*.25).exp().clamp(.5,2.)[:,None]


def update(scale):
    def step(w,g,m,v,lr,b1,b2,bc1,bc2,eps):
        m.lerp_(g,1-b1);v.mul_(b2).addcmul_(g,g,value=1-b2)
        direction=(m/bc1)/((v/bc2).sqrt()+eps)
        w.copy_(IT.norm_preserving(w[None],(direction*scale)[None],lr)[0])
    return step


def test():
    torch.manual_seed(177);w=torch.randn(16,8);g=torch.randn_like(w);m=torch.zeros_like(w);v=m.clone();args=(.02,.9,.98,.1,.02,1e-20)
    a=[x.clone() for x in (w,m,v)];b=[x.clone() for x in (w,m,v)];c=[x.clone() for x in (w,m,v)]
    p=torch.arange(1,17).float();p/=p.sum();scale=multipliers(p.log());assert scale.shape==(16,1) and scale.min()<1<scale.max()
    for i in range(2):
        IT._adamh(a[0],g,a[1],a[2],*args);update(torch.ones_like(scale))(b[0],g,b[1],b[2],*args);update(scale)(c[0],g,c[1],c[2],*args)
        assert all(torch.equal(x,y) for x,y in zip(a,b)) and all(torch.equal(x,y) for x,y in zip(a[1:],c[1:]));torch.testing.assert_close(c[0].norm(),w.norm());assert not torch.equal(c[0],w) and not torch.equal(c[0],a[0])


def run(src,out,seed):
    inp=src/'inputs.json';old=src/f's{seed}t0.json';assert sha(inp)=='310cc1f9fb8a0a2123ee9d0f8275afdd47dc6426ee048d670e4f7adb83772925'
    assert sha(old)==('fc3662ab0b171f9c0a07a79e64f18932cd280d32fcf175d13a828b65b6034b91','0a67e2bcc58455c35319d00a4a860776604f0999b8ff9c58452c3d15d1d3efb5')[seed]
    meta=json.loads(inp.read_text());out.mkdir(exist_ok=False,parents=True)
    for name in ('inputs.json','data.npz'):(out/name).symlink_to((src/name).resolve())
    with np.load(src/'data.npz',allow_pickle=False) as z:bias=z['bias']
    assert S.digest(bias)==meta['hashes']['bias'];scale=multipliers(torch.from_numpy(bias));orig=IT._adamh_c;IT._adamh_c=update(scale)
    try:S.arm(out,seed,0)
    finally:IT._adamh_c=orig
    a,b=[json.loads(x.read_text()) for x in (old,out/old.name)];assert a['init']==b['init'] and a['rows']==b['rows']==meta['hashes'][f'rows{seed}']
    bits=np.array([a['bits'],b['bits']]);assert np.isfinite(bits).all();nb=int(np.array(meta['layout'])[:,0].sum());x,y=bits.sum(1)/nb
    r=dict(seed=seed,control=x,treatment=y,delta=y-x,wins=int((bits[1]<bits[0]).sum()),bytes=nb);S.save(out/'comparison.json',r);print(r,flush=True)

if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1);test()
    if len(sys.argv)>1:run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
