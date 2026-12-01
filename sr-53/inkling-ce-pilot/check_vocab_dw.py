"""Fresh-process operator memory/timing; the CE matrix is synthetic, not a training run."""
import hashlib,json,os,resource,subprocess,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from vocab_dw import vocab_dw

torch.manual_seed(5336);torch.set_num_threads(1)
def ref(g,h):return (g.t() @ h).float()
def peak():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
if len(sys.argv)>1:
    g=torch.randn(2047,128256,dtype=torch.bfloat16);h=torch.randn(2047,512,dtype=torch.bfloat16);initial=peak();t=time.perf_counter();out={'reference':ref,'vocab':vocab_dw}[sys.argv[1]](g,h);dt=time.perf_counter()-t;high=peak();digest=hashlib.sha256(memoryview(out.numpy()).cast('B')).hexdigest();print(json.dumps(dict(arm=sys.argv[1],initial_MiB=initial,peak_MiB=high,seconds=dt,digest=digest)))
else:
    for n,v,d,k in ((1,33,7,16),(257,2049,32,128),(2047,2048,32,129)):
        g=torch.randn(n,v,dtype=torch.bfloat16);h=torch.randn(n,d,dtype=torch.bfloat16);a,b=ref(g,h),vocab_dw(g,h,k);print('tail case',n,v,d,k,'differences',(a!=b).sum().item(),flush=True);assert torch.equal(a,b)
    rows=[]
    for arm in ('reference','vocab'):
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='');rows.append(json.loads(subprocess.check_output([sys.executable,'-I','-B',str(Path(__file__).resolve()),arm],text=True,env=env)));print(rows[-1],flush=True)
    assert rows[0]['digest']==rows[1]['digest']
