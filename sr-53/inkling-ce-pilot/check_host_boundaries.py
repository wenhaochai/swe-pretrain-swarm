"""Host boundary parity and paired CPU operator timing, then matched training updates."""
import hashlib,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task')
import model as M
from host_boundaries import host_boundaries
from bounded_ce import bounded_ce
from optim import MuonH

seed=5322;torch.set_num_threads(1);rng=np.random.default_rng(seed)
data=np.memmap('/data/train/tokens.bin',np.uint32,'r')
def batch(b,t):
    return np.stack([data[o:o+t] for o in rng.integers(len(data)-t+1,size=b)]).astype(np.int64)

def pair(a):
    x=torch.from_numpy(a);return (lambda:M.doc_boundaries(x),lambda:host_boundaries(a,M.EOS_ID))
def verify(a):
    f,g=pair(a);(c,m),(d,n)=f(),g();assert torch.equal(c,d) and c.dtype==d.dtype and m==n

for t in (1,2,33):
    for b in (1,3):
        for a in (np.full((b,t),M.EOS_ID),np.zeros((b,t),np.int64),rng.choice([0,M.EOS_ID],(b,2*t))[:,::2]):verify(a)
for b,t in ((1,2048),(4,2048)):
    us=[[],[]];ratios=[]
    for i in range(40):
        a=batch(b,t);verify(a);fs=pair(a);n=32
        for k in ((0,1) if i%2==0 else (1,0)):
            start=time.perf_counter_ns()
            for _ in range(n):fs[k]()
            us[k].append((time.perf_counter_ns()-start)/(1000*n))
        ratios.append(us[0][-1]/us[1][-1])
    print((b,t),'median us',list(map(statistics.median,us)),'median paired ratio',statistics.median(ratios),flush=True)

xs=[batch(2,33) for _ in range(6)];xs[0][0,9:11]=M.EOS_ID
c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
def trajectory(k):
    torch.manual_seed(seed);m=M.Inkling2Mini(c);m.init_weights(seed);opt=MuonH(m);losses=[]
    for a in xs:
        ids=torch.from_numpy(a);cu,mx=pair(a)[k]();m.zero_grad(set_to_none=True)
        h=m.hidden(ids.flatten(),cu,mx).reshape(*ids.shape,-1)
        l=bounded_ce(h[:,:-1].reshape(-1,h.shape[-1]),m.lm_head.weight,ids[:,1:].flatten(),0,share_cast=False)
        l.backward();opt.step(.006,.002);losses.append(l.item())
    d=hashlib.sha256()
    for v in m.state_dict().values():d.update(memoryview(v.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
    return losses,d.hexdigest()
ref=trajectory(0);assert ref==trajectory(1);print('six losses and final state exact:',ref)
