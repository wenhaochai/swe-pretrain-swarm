"""Fresh-process head-only comparison, full V and uneven 128-row chunks."""
import hashlib,json,resource,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from fp32_head import fp32_head

def native(h,weight,chunk):
    W=weight.bfloat16();out=torch.empty(len(h),len(W),dtype=torch.float32)
    for i in range(0,len(h),chunk):out[i:i+chunk]=(h[i:i+chunk]@W.t()).float()
    return out

torch.set_num_threads(1);torch.manual_seed(5320);arm=sys.argv[1];fn={'reference':native,'direct':fp32_head}[arm]
W=torch.randn(128256,32);dt=[];digest=hashlib.sha256()
for i in range(5):
    h=torch.randn(257,32).bfloat16();start=time.perf_counter();out=fn(h,W,128);dt.append(time.perf_counter()-start);assert out.dtype==torch.float32;digest.update(memoryview(out.numpy()).cast('B'));del out
print(json.dumps(dict(arm=arm,digest=digest.hexdigest(),median_s=statistics.median(dt[1:]),peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)))
