"""Time one explicit CE chunk plus its gradient projections, not the full pilot."""
import hashlib,json,resource,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from scratch_ce import ce_chunk_scratch
sys.path.insert(0,sys.argv[1]);from paired_ce import reference,ce_chunk

torch.set_num_threads(1);torch.manual_seed(5341);arm=sys.argv[2]
fn={'reference':reference,'indexed':ce_chunk,'scratch':ce_chunk_scratch}[arm]
v,d=128256,512;W=torch.randn(v,d,dtype=torch.bfloat16);rows=[]
for n in [256,255]*3:
    h=torch.randn(n,d,dtype=torch.bfloat16);y=torch.randint(v,(n,));w=torch.ones(n);inv=torch.tensor(1/2047.);g=torch.empty(n,v,dtype=torch.bfloat16)
    start=time.perf_counter();loss=fn(h,W,y,w,inv,g);mid=time.perf_counter()
    gh=g @ W;gw=(g.t() @ h).float();end=time.perf_counter();digest=hashlib.sha256()
    for t in (g,gh,gw):digest.update(memoryview(t.view(torch.uint8).numpy()).cast('B'))
    rows.append(dict(n=n,loss=loss.item(),digest=digest.hexdigest(),chunk_s=mid-start,total_s=end-start));del g,gh,gw,t
print(json.dumps(dict(arm=arm,rows=rows,peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
