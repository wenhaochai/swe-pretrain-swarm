"""Paired eager CPU Muon operator and optimizer-step replay; takes pilot source path."""
import hashlib,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import muon_scratch
sys.path.insert(0,sys.argv[1]);sys.path.append('/task');import model as M,optim
from bounded_ce import bounded_ce

torch.set_num_threads(1);seed=5323;torch.manual_seed(seed)
fns=(optim.newton_schulz,muon_scratch.newton_schulz)
for shape in ((12,32,64),(8,128,512),(2,512,512)):
    times=[[],[]]
    for i in range(8):
        n,r,c=shape;g=torch.randn(n,c,r).mT.contiguous() if i%2 else torch.randn(shape)
        if not i:g[0].zero_()
        old=g.clone()
        for j in range(6):assert torch.equal(fns[0](g,j),fns[1](g,j))
        for k in ((0,1) if i%2==0 else (1,0)):
            start=time.perf_counter();fns[k](g);times[k].append(time.perf_counter()-start)
        assert torch.equal(old,g)
    print(shape,'median ms',[1000*statistics.median(x) for x in times],'paired ratio',statistics.median(x/y for x,y in zip(*times)),flush=True)

rng=np.random.default_rng(seed);data=np.memmap('/data/train/tokens.bin',np.uint32,'r');T=64
xs=[torch.from_numpy(data[i:i+T].astype(np.int64))[None] for i in rng.integers(len(data)-T+1,size=10)]
c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
def replay(reverse):
    torch.manual_seed(seed);m=M.Inkling2Mini(c);m.init_weights(seed);opt=optim.MuonH(m);times=[];losses=[]
    for i,ids in enumerate(xs):
        k=int(i%4 in (1,2))^reverse;optim.newton_schulz=fns[k];cu,mx=M.doc_boundaries(ids)
        start=time.perf_counter();m.zero_grad(set_to_none=True);h=m.hidden(ids.flatten(),cu,mx)
        l=bounded_ce(h[:-1],m.lm_head.weight,ids[0,1:],0,share_cast=False);l.backward();opt.step(.006,.002);times.append((k,time.perf_counter()-start));losses.append(l.item())
    d=hashlib.sha256()
    for v in [*m.state_dict().values(),*opt.buf,opt.h_mu,opt.h_nu]:d.update(v.detach().contiguous().numpy().tobytes())
    return losses,d.hexdigest(),times
x=replay(0);y=replay(1);assert x[:2]==y[:2];ratios=[]
for (k,a),(j,b) in zip(x[2][2:],y[2][2:]):
    assert k!=j;ratios.append(b/a if k else a/b)
print('matched complete-step ratio',statistics.median(ratios),'wins',sum(r>1 for r in ratios),'of',len(ratios),'digest',x[1])
