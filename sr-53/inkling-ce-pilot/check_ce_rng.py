"""Test omitting RNG snapshots only in parent CE checkpoints; single CPU thread."""
import hashlib,json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task')
from deterministic_ce import checkpoint_ce
from optim import MuonH
import model as M

torch.set_num_threads(1);torch.manual_seed(5312)
h=torch.randn(2047,32).bfloat16().requires_grad_();W=torch.randn(2048,32).requires_grad_();y=torch.randint(2048,(2047,))
pre=torch.get_rng_state();base=None;times={True:[],False:[]}
for preserve in [True,False]+[True,False,False,True]*3:
    t=time.perf_counter();loss=checkpoint_ce(h,W,y,preserve_rng_state=preserve);dh,dw=torch.autograd.grad(loss,(h,W));times[preserve].append(time.perf_counter()-t)
    assert torch.equal(torch.get_rng_state(),pre)
    if base is None:base=(loss.detach(),dh,dw)
    else:assert all(torch.equal(a,b) for a,b in zip(base,(loss,dh,dw)))
print('operator median seconds, reference/candidate:',[statistics.median(times[k][1:]) for k in (True,False)],flush=True)
mode=sys.argv[1];assert mode in ('forward','reverse');T=258;c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
rng=np.random.default_rng(5312);tokens=np.memmap('/data/train/tokens.bin',np.uint32,'r');seqs=[torch.from_numpy(tokens[o:o+T].astype(np.int64))[None] for o in rng.integers(len(tokens)-T+1,size=10)]
torch.manual_seed(5312);m=M.Inkling2Mini(c);m.init_weights(5312);opt=MuonH(m);rows=[];pre=torch.get_rng_state()
for step,ids in enumerate(seqs):
    keep=step%2==0 if step<2 else (step-2)%4 in (0,3)
    if mode=='reverse':keep=not keep
    cu,mx=M.doc_boundaries(ids);t=time.perf_counter();m.zero_grad(set_to_none=True);x=m.hidden(ids.flatten(),cu,mx);l=checkpoint_ce(x[:-1],m.lm_head.weight,ids[0,1:],preserve_rng_state=keep);l.backward();opt.step(.006,.002);rows.append([keep,time.perf_counter()-t,l.item()]);assert torch.equal(torch.get_rng_state(),pre)
digest=hashlib.sha256()
for x in m.state_dict().values():digest.update(memoryview(x.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
print(json.dumps(dict(mode=mode,rows=rows,digest=digest.hexdigest(),tensors=len(m.state_dict()))))
