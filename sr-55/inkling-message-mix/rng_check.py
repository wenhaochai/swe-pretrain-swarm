"""python -I -B rng_check.py /opt/start/arch/inkling_2_mini/model.py"""
import copy,hashlib,importlib.util,json,statistics,sys,time
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from deterministic_ckpt import grad_ckpt as no_stash
p=Path(sys.argv[1]);assert hashlib.sha256(p.read_bytes()).hexdigest()=='e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf'
s=importlib.util.spec_from_file_location('inkling',p);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)
torch.set_num_threads(1);torch.manual_seed(55);ref=M.grad_ckpt
c=dict(M.CONFIG,hidden=64,vocab=128,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=32,sliding_window_size=64,checkpoint_loop=True)
a=M.Inkling2Mini(c);a.init_weights(55);nets={'reference':a,'no_stash':copy.deepcopy(a)};opts={k:torch.optim.SGD(v.parameters(),lr=.003) for k,v in nets.items()};rows=torch.randint(0,128,(12,129));cu=torch.tensor([0,37,128],dtype=torch.int32)
# Negative control: disabled stashing must not be generalized to randomized blocks.
def dropout_probe(fn):
    torch.manual_seed(75);x=torch.ones(256,requires_grad=True);fn(lambda z:F.dropout(z,p=.5,training=True).square(),x,use_reentrant=False).sum().backward();return x.grad
assert not torch.equal(dropout_probe(ref),dropout_probe(no_stash))
wall={k:[] for k in nets};losses=[];order=list(nets)
for i,ids in enumerate(rows):
    pair=[]
    for arm in (order if i%2==0 else order[::-1]):
        M.grad_ckpt=ref if arm=='reference' else no_stash
        net=nets[arm];opt=opts[arm];rng=torch.get_rng_state();t=time.perf_counter();opt.zero_grad(set_to_none=True);h=net.hidden(ids[:-1],cu,91);loss=F.cross_entropy(net.lm_head(h.float()),ids[1:]);loss.backward();opt.step();elapsed=time.perf_counter()-t
        assert torch.equal(torch.get_rng_state(),rng);pair.append(loss.item())
        if i>=2:wall[arm].append(elapsed)
    assert pair[0]==pair[1];losses.append(pair[0]);assert all(torch.equal(x.grad,y.grad) for x,y in zip(a.parameters(),nets['no_stash'].parameters()))
b=nets['no_stash'].state_dict();assert all(torch.equal(t,b[k]) for k,t in a.state_dict().items())
print(json.dumps(dict(updates=len(rows),losses=losses,final_tensors=len(b),steps_s={k:1/statistics.median(v) for k,v in wall.items()},seconds=wall,dropout_negative_control=True)))
