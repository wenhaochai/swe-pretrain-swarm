"""Fresh-process peak RSS for full-width one-tile explicit CE forward and backward."""
import hashlib,json,os,resource,subprocess,sys,time
from pathlib import Path


def one(n,arm):
    import torch
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from paired_ce import ExplicitCE,ce_chunk
    from deferred_dw import DeferredDW
    def peak():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    torch.manual_seed(5331+n);torch.set_num_threads(1)
    W=torch.randn(128256,512,requires_grad=True);h=torch.randn(n,512,dtype=torch.bfloat16,requires_grad=True);y=torch.randint(len(W),(n,));go=torch.tensor(-1.6543)
    from subtile_ce import subtile_ce
    wrapper,inner={'reference':(ExplicitCE,ce_chunk),'deferred':(DeferredDW,ce_chunk),'subtile':(ExplicitCE,subtile_ce)}[arm]
    initial=peak();t=time.perf_counter();l=wrapper.apply(h,W,y,inner,None);mid=time.perf_counter();forward=peak()
    saved=sum(v.untyped_storage().nbytes() for v in l.grad_fn.saved_tensors)
    grads=torch.autograd.grad(l,(h,W),go);end=time.perf_counter();both=peak();d=hashlib.sha256()
    for v in (l,*grads):d.update(memoryview(v.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
    return dict(n=n,arm=arm,peak_MiB=[initial,forward,both],saved_bytes=saved,digest=d.hexdigest(),seconds=[mid-t,end-mid])

if len(sys.argv)>1:print(json.dumps(one(int(sys.argv[1]),sys.argv[2])))
else:
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    for n,arms in ((255,('reference','deferred')),(256,('deferred','reference'))):
        rows=[json.loads(subprocess.check_output([sys.executable,'-I','-B',str(Path(__file__).resolve()),str(n),arm],env=env,text=True)) for arm in arms];assert rows[0]['digest']==rows[1]['digest'];print(json.dumps(rows),flush=True)
