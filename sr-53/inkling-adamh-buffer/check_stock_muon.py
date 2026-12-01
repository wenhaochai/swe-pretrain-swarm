"""Stock block-matrix phase only; boundary follows sr-56/inkling-norm-scratch@51a60d00."""
import copy,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import muon_scratch
sys.path.insert(0,sys.argv[1]);import model as M,optim

class EndMuon(Exception):pass
def boundary(group):
    if group=='head':raise EndMuon
    assert group=='muon'

torch.set_num_threads(1);torch.manual_seed(5324)
m=M.Inkling2Mini(dict(M.CONFIG,vocab=256));m.init_weights(5324)
opts=[optim.MuonH(m),optim.MuonH(copy.deepcopy(m))];fns=(optim.newton_schulz,muon_scratch.newton_schulz)
print('matrices',len(opts[0].muon),'elements',sum(p.numel() for p in opts[0].muon),flush=True)
wall=[[],[]];cpu=[[],[]]
for i in range(5):
    for a,b in zip(opts[0].muon,opts[1].muon):a.grad=torch.randn_like(a);b.grad=a.grad.clone()
    for k in ((0,1) if i%2 else (1,0)):
        optim.newton_schulz=fns[k];t=time.perf_counter();c=time.process_time()
        try:opts[k].step(.006,.002,boundary)
        except EndMuon:pass
        else:raise AssertionError('missing phase boundary')
        wall[k].append(time.perf_counter()-t);cpu[k].append(time.process_time()-c)
    for name in ('muon','buf'):
        assert all(torch.equal(a,b) for a,b in zip(getattr(opts[0],name),getattr(opts[1],name)))
    print(i,'wall',[v[-1] for v in wall],'cpu',[v[-1] for v in cpu],flush=True)
ratios=[a/b for a,b in zip(wall[0][1:],wall[1][1:])];print('median paired reference/scratch',statistics.median(ratios),'wins',sum(r>1 for r in ratios),'of',len(ratios))
