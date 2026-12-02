"""Isolated stock64 vs rolled64 dK/dV comparison; not an optimizer-step benchmark."""
import hashlib,importlib.util,json,os,sys,traceback
from itertools import permutations
from pathlib import Path
import torch
import torch.distributed as dist

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'inkling-dkv-pilot'))
from interior_gpu_gate import case,report
from rank_guard import root_status

HASHES=('e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf','dd227967a6b76c5ac9f131edea866256a95ab855b7107b24aaf0d968084f4314')

def models(paths):
    result=[]
    for path,sha in zip(paths,HASHES,strict=True):
        p=Path(path);assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
        spec=importlib.util.spec_from_file_location('model_'+sha[:8],p);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);result.append(m)
    return result

def agreed(device,stage,fn):
    # fn must be local only. Recoverable Python/compile exceptions must not leave peers timing alone.
    fail=torch.zeros((),dtype=torch.int32,device=device);value=None
    try:value=fn()
    except Exception:
        fail.fill_(1)
        try:traceback.print_exc()
        except Exception:pass
    dist.all_reduce(fail,op=dist.ReduceOp.MAX)
    if fail.item():raise RuntimeError(f'one or more ranks failed: {stage}')
    return value

def prepare(arms,cpu,w,device):
    q,k,v,r,s,ds=[x.to(device) for x in cpu];n,h,d=q.shape;kv=k.shape[1]
    cuts=torch.cat((ds.unique_consecutive(),ds.new_tensor([n])));de=cuts[1:].repeat_interleave(cuts.diff().long());out=torch.empty_like(q);lse=torch.empty_like(s)
    do=torch.randn(q.shape,generator=torch.Generator().manual_seed(5359)).to(device=device,dtype=q.dtype)
    args=(*q.stride()[:2],*k.stride()[:2],*r.stride()[:2],s.stride(0),n,d**-.5)
    kw=dict(GQA_GROUPS=h//kv,HD=d,REL_EXTENT=r.shape[-1],WINDOW=w or 1024,IS_SLIDING=bool(w),BLOCK_M=64,BLOCK_N=64)
    arms[0]._inkling_attn_fwd_kernel[((n+63)//64,h)](q,k,v,r,s,ds,out,lse,*args,H=h,num_warps=4,num_stages=2,**kw)
    delta=(do.float()*out.float()).sum(-1).contiguous()
    def launch(i,pair):
        arms[i]._inkling_attn_bwd_dkv_kernel[((n+63)//64,kv)](q,k,v,r,do,lse,delta,de,*pair,*args,num_warps=(4,8)[i],num_stages=(2,1)[i],**kw)
    return launch,k

def require_equal(pairs):
    for name,(a,b) in zip(('dK','dV'),zip(*pairs)):
        if not torch.isfinite(a).all() or not torch.equal(a,b):raise ValueError(f'{name} nonfinite or mismatch ({int((a!=b).sum())} differing elements)')

def checked(arms,cpu,w,device):
    launch,k=prepare(arms,cpu,w,device);pairs=[tuple(torch.full_like(k,float('nan')) for _ in range(2)) for _ in arms]
    for i,pair in enumerate(pairs):launch(i,pair)
    require_equal(pairs);return launch,pairs[0]

@torch.no_grad()
def gate(paths):
    device=torch.device('cuda',torch.cuda.current_device());rank=dist.get_rank()
    def init():
        if dist.get_world_size()!=8 or dist.get_backend()!='nccl' or torch.cuda.get_device_capability(device)!=(9,0):raise ValueError('requires eight SM90 NCCL ranks')
        return models(paths),case(rank)
    arms,cpu=agreed(device,'setup',init)
    for w in (0,1024):
        launch,pair=agreed(device,'warmup/parity',lambda:checked(arms,cpu,w,device));times=torch.empty(6,3,dtype=torch.float64,device=device)
        def interval(i):
            start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)];start.record()
            for _ in range(16):launch(i,pair)
            end.record();end.synchronize();return start.elapsed_time(end)/16
        for row,order in enumerate(permutations(range(3))):
            for label in order:
                dist.barrier();times[row,label]=agreed(device,'event interval',lambda:interval(int(label==2)))
        dist.all_reduce(times,op=dist.ReduceOp.MAX)
        root_status(device,'gate report',lambda:print(json.dumps(dict(window=w,max_rank_ms=times.tolist(),ratios=report(times.cpu()))),flush=True))

if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
    try:gate(sys.argv[1:])
    finally:dist.destroy_process_group()
