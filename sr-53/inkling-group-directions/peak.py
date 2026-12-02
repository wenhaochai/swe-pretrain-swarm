"""Fresh CPU process: direction creation + orientation-normalized stack consumption only."""
import resource,sys,time
from pathlib import Path
import torch
p=Path(__file__).resolve().parent;sys.path.insert(0,str(p));from nesterov import directions
sys.path.insert(0,str(p.parent/'inkling-dkv-pilot'));import model as M
arm=sys.argv[1];assert arm in ('parent','global','group');torch.set_num_threads(1);torch.manual_seed(5386)
with torch.device('meta'):
    net=M.Inkling2Mini(M.CONFIG);sh=[p.shape for blk in net.layers for p in blk.parameters() if p.ndim==2]
g=[torch.randn(s) for s in sh];buf=[torch.randn(s) for s in sh];groups={}
for i,s in enumerate(sh):groups.setdefault(tuple(sorted(s)),[]).append(i)
size=[sum(g[i].numel()*4 for i in idx) for idx in groups.values()];peak=lambda:resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
before=peak();t=time.perf_counter();upd=torch._foreach_add(g,torch._foreach_mul(buf,.95)) if arm=='parent' else directions(g,buf,.95) if arm=='global' else None
samples=[]
for idx in groups.values():
    u=directions([g[i] for i in idx],[buf[i] for i in idx],.95) if upd is None else [upd[i] for i in idx];stack=torch.stack([x.mT if x.shape[0]>x.shape[1] else x for x in u]);del u;samples.append(stack[0,0,0].item());del stack
print(arm,'matrices',len(g),'groups',len(groups),'all_B',sum(size),'largest_B',max(size),'growth_KiB',peak()-before,'wall_s',time.perf_counter()-t,'samples',samples,flush=True)
