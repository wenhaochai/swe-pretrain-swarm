"""Complete stock-shaped matrix phase, independent fresh-process seed pairs."""
import hashlib,json,resource,sys,time
from pathlib import Path
import torch
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here));import optim_direct
sys.path.insert(0,str(here.parent/'inkling-group-directions'));import optim_group
sys.path.insert(0,str(here.parent/'inkling-dkv-pilot'));import model as M
arm,seed=sys.argv[1:];torch.manual_seed(int(seed));torch.set_num_threads(1);net=M.Inkling2Mini(dict(M.CONFIG,vocab=64));net.init_weights(int(seed));opt={'group':optim_group,'direct':optim_direct}[arm].MuonH(net)
for p,b in zip(opt.muon,opt.buf):p.grad=torch.randn_like(p);b.normal_()
class Done(Exception):pass
def wait(g):
    if g=='head':raise Done
rss=lambda:resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
before=rss();t=time.perf_counter();cpu=time.process_time()
try:opt.step(.006,.002,wait)
except Done:pass
else:raise AssertionError('missing matrix phase boundary')
wall=time.perf_counter()-t;work=time.process_time()-cpu;after=rss();h=hashlib.sha256()
for p,b in zip(opt.muon,opt.buf):
    for x in (p,p.grad,b):assert torch.isfinite(x).all();h.update(x.detach().numpy().tobytes())
print(json.dumps(dict(arm=arm,seed=seed,matrices=len(opt.muon),sha=h.hexdigest(),before=before,after=after,delta_kib=after-before,wall=wall,cpu=work)),flush=True)
