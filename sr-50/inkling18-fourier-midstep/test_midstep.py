"""Synthetic tensors only: run before any fit. Real /399 optimizer and eager attention."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True;sys.path.insert(0,str(Path(__file__).resolve().parent))
import fit as f
import torch
from torch import nn
M,O,K=f.source()
class Tiny(nn.Module):
    def __init__(self):
        super().__init__();self.embed=nn.Embedding(16,4);self.lm_head=nn.Linear(4,16);b=nn.Module();b.rel_proj=nn.Linear(3,14,bias=False);b.decoy=nn.Linear(3,14,bias=False);b.fourier_rel_near=4;b.fourier_rel_freqs=2;self.layers=nn.ModuleList([b])

def step(alpha):
    torch.manual_seed(92);m=Tiny();o=O.ShardedInklingMuonH(m);t=f.MidStep(m,o,K);w,a,p,n,B=t.tables[0];before=w.clone();old=t.before();o.zero_grads()
    for param in o.muon_params:param.grad=torch.randn_like(param)
    o.step(.1,.01,torch.randn_like(o.head),[]);star=w.clone();sact=a.clone();sleaf=p.clone();decoy=m.layers[0].decoy.weight.clone();mom=o.buf_sh[(3,14)].clone();v=o.v_bufs[(3,14)].clone();rawslots=o.P_sh[(3,14)].clone();t.apply(old,alpha)
    assert torch.equal(rawslots[1],o.P_sh[(3,14)][1]) and torch.equal(decoy,m.layers[0].decoy.weight) and torch.equal(mom,o.buf_sh[(3,14)]) and torch.equal(v,o.v_bufs[(3,14)])
    assert torch.equal(w[:n],star[:n]) and torch.equal(p,a.float()) and torch.equal(a,w.bfloat16());assert torch.equal(sleaf,sact.float())
    if alpha==1:assert torch.equal(w,star) and torch.equal(a,sact)
    d=(star-before)[n:];after=(w-before)[n:];assert (B@d).norm()>.001
    torch.testing.assert_close(B@after,alpha*(B@d),atol=2e-7,rtol=1e-5);torch.testing.assert_close(after-B.T@(B@after),d-B.T@(B@d),atol=2e-7,rtol=1e-5)
    torch.testing.assert_close(star.norm(),before.norm());assert alpha==1 or abs(float(w.norm()-before.norm()))>1e-6
    o.swa_update();o.sync_swa_to_model();torch.testing.assert_close(p,w);return float((B@(a.float()-before)[n:]).norm())
for alpha in (0.,.186,1.):print('alpha',alpha,'rounded visible mid step norm',step(alpha))
# Check projected bias and lag boundaries in production CPU dispatch. Zero Q,K,
# identity V and zero sink expose softmax probability ratios directly.
b=Tiny().layers[0];b.fourier_rel_near=4;b.fourier_rel_freqs=2;b.rel_ext=14;b.window=14;b.is_sliding=False
T=18;q=torch.zeros(T,1,T);v=torch.eye(T).reshape(T,1,T);r=torch.randn(T,1,3);s=torch.zeros(T,1);cu=torch.tensor([0,T],dtype=torch.int32);meta=(None,)*6+(cu,)
def attn():return M._ckpt_attn(b,q,q,v,r,s,meta)
y=attn();w=b.rel_proj.weight;B=K._get_dct_basis(10,2,w.device);eff=torch.cat((w[:4],B.T@(B@w[4:])));scores=torch.zeros(T);scores[-14:]=(eff@r[-1,0]).flip(0);expected=torch.softmax(torch.cat((scores,torch.zeros(1))),0)[:-1];torch.testing.assert_close(y[-1,0],expected);y[-1,0,-7].backward();assert w.grad[4:].norm()>0
# Full end-to-end small-shape source path, no train-derived inputs or fitting.
m,o=f.build((M,O,K),99,(128,126,127));ids=torch.arange(36)%128;cu=torch.tensor([0,18,36],dtype=torch.int32);h=m.hidden(ids,cu,18);alt=ids.clone();alt[:18]+=4;alt[28:]+=1;torch.testing.assert_close(m.hidden(alt,cu,18)[18:28],h[18:28],rtol=0,atol=0);h[-1,0].backward();assert all(b.rel_proj.weight.grad is not None for b in m.layers);print('synthetic checks passed')
