"""Per-arm, fresh-process CPU checkpoint boundary comparison; train input only."""
import hashlib,json,resource,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task')
import model as M
from optim import MuonH
from deterministic_ce import checkpoint_ce
from tail_checkpoint_ce import tail_checkpoint_ce

torch.set_num_threads(1);torch.manual_seed(5314);arm,mode=sys.argv[1:];assert arm in ('parent','tail','shared','bounded')
fn=(lambda h,W,y:checkpoint_ce(h,W,y,preserve_rng_state=True)) if arm=='parent' else (lambda h,W,y:tail_checkpoint_ce(h,W,y,share_cast=arm=='shared'))
if arm=='bounded':
    from bounded_ce import bounded_ce
    fn=lambda h,W,y:bounded_ce(h,W,y,1)
digest=hashlib.sha256();losses=[];dt=[]
def save(x):digest.update(memoryview(x.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
if mode=='operator':
    h=torch.randn(257,32).bfloat16().requires_grad_();W=torch.randn(128256,32).requires_grad_()
    for _ in range(4):
        y=torch.randint(len(W),(len(h),));t=time.perf_counter();l=fn(h,W,y);gh,gw=torch.autograd.grad(l,(h,W));dt.append(time.perf_counter()-t);save(gh);save(gw);losses.append(l.item());del gh,gw,l
elif mode in ('training','training514'):
    T=514 if mode=='training514' else 258;c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
    m=M.Inkling2Mini(c);m.init_weights(5314);opt=MuonH(m);rng=np.random.default_rng(5314);tok=np.memmap('/data/train/tokens.bin',np.uint32,'r')
    for o in rng.integers(len(tok)-T+1,size=8):
        ids=torch.from_numpy(tok[o:o+T].astype(np.int64))[None];cu,mx=M.doc_boundaries(ids);t=time.perf_counter();m.zero_grad(set_to_none=True);h=m.hidden(ids.flatten(),cu,mx);l=fn(h[:-1],m.lm_head.weight,ids[0,1:]);l.backward();opt.step(.006,.002);dt.append(time.perf_counter()-t);losses.append(l.item())
    for x in m.state_dict().values():save(x)
else:raise ValueError(mode)
print(json.dumps(dict(mode=mode,arm=arm,losses=losses,digest=digest.hexdigest(),median_s=statistics.median(dt[1:]),peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
