"""Trace Linux current and high-water CPU RSS at full-head projection boundaries."""
import hashlib,json,resource,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from lifetime_ce import LifetimeCE,forward
from indexed_ce import ce_chunk
from vocab_dw import vocab_dw
from subtile_ce import subtile_ce
from reuse_ce import reuse_ce
from subtile_reuse import subtile_reuse

arm=sys.argv[1];assert arm in ('reference','release','vocab','combined','combined_release','reuse','reuse_release','subtile_reuse_release');joint=arm.startswith('combined');trace={}
release_weight=arm in ('combined_release','reuse_release','subtile_reuse_release')
fn=subtile_reuse if arm=='subtile_reuse_release' else reuse_ce if arm.startswith('reuse') else subtile_ce if joint else ce_chunk
def mark(phase):
    status=Path('/proc/self/status').read_text().splitlines();current=int(next(s for s in status if s.startswith('VmRSS:')).split()[1]);trace[phase]=[current/1024,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024]
class Probe(LifetimeCE):
    @staticmethod
    def forward(ctx,h,weight,y,fn,check):return forward(ctx,h,weight,y,fn,check,arm=='release',mark,vocab_dw if joint or release_weight or arm=='vocab' else None,release_weight=release_weight)

n=2047;torch.manual_seed(5331+n);torch.set_num_threads(1);W=torch.randn(128256,512,requires_grad=True);h=torch.randn(n,512,dtype=torch.bfloat16,requires_grad=True);y=torch.randint(len(W),(n,));go=torch.tensor(-1.6543)
mark('initial');start=time.perf_counter();loss=Probe.apply(h,W,y,fn,None);mark('returned');grads=torch.autograd.grad(loss,(h,W),go);elapsed=time.perf_counter()-start;mark('backward');d=hashlib.sha256()
for t in (loss,*grads):d.update(memoryview(t.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
print(json.dumps(dict(arm=arm,elapsed_s=elapsed,current_peak_MiB=trace,digest=d.hexdigest())),flush=True);assert d.hexdigest()=='ec22c94f6d9611ffcc04346a02f0ce8125656633b3da88899db641e97fc71ce1'
