"""Isolated native dK/dV warp comparison; all ranks must call before training."""
import json,os,sys
from itertools import permutations
from pathlib import Path
import torch
import torch.distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parent));from interior_gpu_gate import case,report,M


from rank_guard import root_status


def prepare(cpu,w,device):
    q,k,v,r,s,ds=[x.to(device) for x in cpu];n,h,d=q.shape;kv=k.shape[1]
    cuts=torch.cat((ds.unique_consecutive(),ds.new_tensor([n])))
    de=cuts[1:].repeat_interleave(cuts.diff().long());out=torch.empty_like(q);lse=torch.empty_like(s)
    do=torch.randn(q.shape,generator=torch.Generator().manual_seed(5359)).to(device=device,dtype=q.dtype)
    args=(*q.stride()[:2],*k.stride()[:2],*r.stride()[:2],s.stride(0),n,d**-.5)
    kw=dict(GQA_GROUPS=h//kv,HD=d,REL_EXTENT=r.shape[-1],WINDOW=w or 1024,IS_SLIDING=bool(w),BLOCK_M=64,BLOCK_N=64,num_stages=2)
    M._inkling_attn_fwd_kernel[((n+63)//64,h)](q,k,v,r,s,ds,out,lse,*args,H=h,num_warps=4,**kw)
    delta=(do.float()*out.float()).sum(-1).contiguous()
    kw=dict(kw,BLOCK_M=32,num_stages=1)
    def launch(dk,dv,warps):
        M._inkling_attn_bwd_dkv_kernel[((n+63)//64,kv)](q,k,v,r,do,lse,delta,de,dk,dv,*args,num_warps=warps,**kw)
    return launch,k,do


@torch.no_grad()
def gate():
    if not dist.is_initialized() or dist.get_world_size()!=8 or dist.get_backend()!='nccl':raise RuntimeError('requires eight initialized NCCL ranks')
    rank=dist.get_rank();device=torch.device('cuda',torch.cuda.current_device());cpu=case(rank)
    for w in (0,1024):
        launch,k,_=prepare(cpu,w,device);pairs=[tuple(torch.full_like(k,float('nan')) for _ in range(2)) for _ in range(2)]
        for warps,pair in zip((4,8),pairs):launch(*pair,warps)
        failed=torch.tensor([not(torch.isfinite(a).all() and torch.equal(a,b)) for a,b in zip(*pairs)],dtype=torch.int32,device=device);dist.all_reduce(failed,op=dist.ReduceOp.MAX)
        if failed.any():raise RuntimeError(f'dK/dV parity failed: {failed.tolist()}')
        times=torch.empty(6,3,dtype=torch.float64)
        for i,order in enumerate(permutations(range(3))):
            for label in order:
                dist.barrier();torch.cuda.synchronize();a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)];a.record()
                for _ in range(16):launch(*pairs[0],8 if label==2 else 4)
                b.record();b.synchronize();times[i,label]=a.elapsed_time(b)/16
        times=times.to(device);dist.all_reduce(times,op=dist.ReduceOp.MAX)
        root_status(device,'gate report',lambda:print(json.dumps(dict(kernel='dkv',window=w,max_rank_ms=times.tolist(),ratios=report(times.cpu()))),flush=True))

if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
    try:gate()
    finally:dist.destroy_process_group()
