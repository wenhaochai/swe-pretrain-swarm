"""Stock block-matrix phase only; boundary follows sr-56/inkling-norm-scratch@51a60d00."""
import argparse,copy,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import muon_scratch
parser=argparse.ArgumentParser();parser.add_argument('source');parser.add_argument('--seed',type=int,default=5324)
parser.add_argument('--reverse',action='store_true');parser.add_argument('--control',action='store_true');args=parser.parse_args()
sys.path.insert(0,args.source);import model as M,optim

class EndMuon(Exception):pass
def boundary(group):
    if group=='head':raise EndMuon
    assert group=='muon'

torch.set_num_threads(1);torch.manual_seed(args.seed)
m=M.Inkling2Mini(dict(M.CONFIG,vocab=256));m.init_weights(args.seed)
opts=[optim.MuonH(m),optim.MuonH(copy.deepcopy(m))];fns=(optim.newton_schulz,optim.newton_schulz if args.control else muon_scratch.newton_schulz)
print('matrices',len(opts[0].muon),'elements',sum(p.numel() for p in opts[0].muon),flush=True)
wall=[[],[]];cpu=[[],[]]
for i in range(5):
    for a,b in zip(opts[0].muon,opts[1].muon):a.grad=torch.randn_like(a);b.grad=a.grad.clone()
    for k in ((0,1) if (i%2)^args.reverse else (1,0)):
        optim.newton_schulz=fns[k];t=time.perf_counter();c=time.process_time()
        try:opts[k].step(.006,.002,boundary)
        except EndMuon:pass
        else:raise AssertionError('missing phase boundary')
        wall[k].append(time.perf_counter()-t);cpu[k].append(time.process_time()-c)
    for name in ('muon','buf'):
        assert all(torch.equal(a,b) for a,b in zip(getattr(opts[0],name),getattr(opts[1],name)))
    print(i,'wall',[v[-1] for v in wall],'cpu',[v[-1] for v in cpu],flush=True)
for name,ts in [('wall',wall),('cpu',cpu)]:
    ratios=[a/b for a,b in zip(ts[0][1:],ts[1][1:])];print(name,'median paired label-0/label-1',statistics.median(ratios),'wins',sum(r>1 for r in ratios),'of',len(ratios))
