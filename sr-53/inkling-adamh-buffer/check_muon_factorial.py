"""Stock D512 Muon block phase only; 2x2 scratch NS and norm-preserving update."""
import copy,json,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));import muon_scratch
from matrix_norm_update import norm_preserving_scratch
sys.path.insert(0,sys.argv[1]);import model as M,optim

class EndMuon(Exception):pass
def boundary(group):
    if group=='head':raise EndMuon
    assert group=='muon'

seed=5344;torch.manual_seed(seed);torch.set_num_threads(1)
m=M.Inkling2Mini(dict(M.CONFIG,vocab=256));m.init_weights(seed)
opts=[optim.MuonH(m if k==0 else copy.deepcopy(m)) for k in range(4)]
ns=(optim.newton_schulz,muon_scratch.newton_schulz);norm=(optim.norm_preserving,norm_preserving_scratch);times=[]
for i in range(5):
    for idx,p in enumerate(opts[0].muon):
        p.grad=torch.randn_like(p)
        for opt in opts[1:]:opt.muon[idx].grad=p.grad.clone()
    row=[None]*4
    for j in range(4):
        k=(i+j)%4;optim.newton_schulz=ns[k&1];optim.norm_preserving=norm[k>>1];w=time.perf_counter();c=time.process_time()
        try:opts[k].step(.006,.002,boundary)
        except EndMuon:pass
        else:raise AssertionError('missing phase boundary')
        row[k]=(time.perf_counter()-w,time.process_time()-c)
    for opt in opts[1:]:
        for name in ('muon','buf'):assert all(torch.equal(p,q) for p,q in zip(getattr(opts[0],name),getattr(opt,name)))
    times.append(row);print('step',i,row,flush=True)
for t,name in enumerate(('wall','process')):
    for k,arm in enumerate(('stock','ns','norm','both')):
        r=[a[0][t]/a[k][t] for a in times[1:]];print(json.dumps(dict(clock=name,arm=arm,median_stock_over_arm=statistics.median(r),wins=sum(v>1 for v in r),summed_ratio=sum(a[0][t] for a in times[1:])/sum(a[k][t] for a in times[1:]))))
