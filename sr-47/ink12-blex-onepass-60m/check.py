"""Small synthetic CPU checks for the exact one-pass GPU source recipe."""
import math
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import model as M
from optim_zero1 import ShardedInklingMuonH
import torch

torch.set_num_threads(1)
torch.manual_seed(42)
c=dict(M.CONFIG, hidden=64, inter=192, vocab=256, seq_len=64, heads=4, kv_heads=2, head_dim=16,
       layers=12, loop_start=3, loop_end=9, loop_num_passes=1, loop_gate_rank=16,
       sliding_window_size=32, d_rel=16, rel_extent=64, qk_l2_clip_threshold=8.,
       rel_l2_clip_threshold=8., lexmix_mode='boundary8', emb_drop=0., eos_id=255)
m=M.Inkling2Mini(c); m.init_weights(42); assert m.num_ve==4
opt=ShardedInklingMuonH(m,rank=0,world=1)
ids=torch.randint(0,250,(1,64)); ids[0,31]=255

def forward(x):
    cu,ml=M.doc_boundaries(x,eos_id=255); return m.hidden(x.flatten(),cu,ml).float()

def backward(ck, split):
    m.c.update(checkpoint_loop=ck,split_checkpoint_loop=split); opt.zero_grads()
    h=forward(ids); w=opt.head_act.detach().requires_grad_(True)
    loss=torch.nn.functional.cross_entropy(torch.nn.functional.linear(h,w.float())[:-1],ids.flatten()[1:]); loss.backward()
    for param in [p.weight for p in m.ve_projs]+list(m.ve_gates_1d)+list(m.ve_biases_1d):
        assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().max()>0
    return h.detach(),[p.weight.grad.clone() for p in m.ve_projs],w.grad
h0,g0,_=backward(False,False)
for split in (True,False):
    h,g,wg=backward(True,split); assert torch.equal(h,h0) and all(torch.equal(a,b) for a,b in zip(g0,g))
before=m.ve_projs[0].weight.detach().clone(); opt.step(.01,.001,wg.float(),[],mom_cd_frac=0.,batch_mult=1.);opt.sync_fp32_to_model(); assert not torch.equal(m.ve_projs[0].weight,before)
m.eval()
with torch.no_grad():
    h=forward(ids); altered=ids.clone(); altered[:,45:]=7
    assert torch.equal(h[:45],forward(altered)[:45]); altered=ids.clone(); altered[:,:31]=8
    assert torch.equal(h[32:],forward(altered)[32:]); assert torch.equal(h,forward(ids))
print('4 learned value paths; all projection/gate gradients live; optimizer step changed weights; checkpoint modes matched; causal, document and repeat checks passed')
