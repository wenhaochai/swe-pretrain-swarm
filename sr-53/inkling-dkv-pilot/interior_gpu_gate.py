"""Native BF16 forward-only smoke gate; call on every rank after NCCL initialization."""
from itertools import permutations
import json,math,os,statistics,sys
from pathlib import Path
import torch
import torch.distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parent));import model as M
from interior_oracle import oracle


def case(rank,n=2048):
    rng=torch.Generator().manual_seed(5357+rank);cuts=([0,65,n] if rank%2 else [0,n]);idx=torch.arange(n)
    ds=torch.tensor(cuts,dtype=torch.int32)[torch.searchsorted(torch.tensor(cuts[1:]),idx,right=True)]
    def sample(*shape):return torch.randn(shape,generator=rng).bfloat16()
    return sample(n,6,64),sample(n,2,64),sample(n,2,64),sample(n,6,1024),torch.randn(n,6,generator=rng),ds


def report(times):
    if times.shape!=(6,3) or not torch.isfinite(times).all() or not (times>0).all():raise ValueError('expected positive finite 6x3 durations')
    return {name:dict(summed=float(times[:,a].sum()/times[:,b].sum()),median=statistics.median((times[:,a]/times[:,b]).tolist())) for name,a,b in [('A/A',0,1),('A/B',0,2),('A2/B',1,2)]}


@torch.no_grad()
def gate():
    if not dist.is_initialized() or dist.get_world_size()!=8 or dist.get_backend()!='nccl':raise RuntimeError('requires eight initialized NCCL ranks')
    rank=dist.get_rank();device=torch.device('cuda',torch.cuda.current_device());cpu=case(rank);q,k,v,r,s,ds=[x.to(device) for x in cpu];n=len(q)
    def launch(out,lse,w,flag):
        M._inkling_attn_fwd_kernel[((n+63)//64,6)](q,k,v,r,s,ds,out,lse,*q.stride()[:2],*k.stride()[:2],*r.stride()[:2],s.stride(0),n,64**-.5,H=6,GQA_GROUPS=3,HD=64,REL_EXTENT=1024,WINDOW=1024,IS_SLIDING=bool(w),BLOCK_M=64,BLOCK_N=64,INTERIOR=flag,num_warps=4,num_stages=2)
    for w in (0,1024):
        buffers=[(torch.empty_like(q),torch.empty_like(s)) for _ in range(2)]
        for i,pair in enumerate(buffers):launch(*pair,w,bool(i))
        ro,rl=oracle(*cpu,w);out,lse=buffers[0];errors=torch.tensor([float(not all(torch.equal(a,b) for a,b in zip(*buffers))),float((out.cpu().float()-ro.float()).abs().max()),float((lse.cpu()-rl).abs().max())],device=device)
        errors.masked_fill_(~torch.isfinite(errors),float('inf'));dist.all_reduce(errors,op=dist.ReduceOp.MAX);e=errors.tolist()
        if not all(map(math.isfinite,e)) or e[0] or e[1]>0.016 or e[2]>2e-5:raise RuntimeError(f'BF16 attention parity failed: {e}')
        times=torch.empty(6,3,dtype=torch.float64)
        for i,order in enumerate(permutations(range(3))):
            for label in order:
                dist.barrier();torch.cuda.synchronize();start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);start.record()
                for _ in range(16):launch(out,lse,w,label==2)
                end.record();end.synchronize();times[i,label]=start.elapsed_time(end)/16
        times=times.to(device);dist.all_reduce(times,op=dist.ReduceOp.MAX)
        if rank==0:print(json.dumps(dict(window=w,max_errors=e,max_rank_event_ms=times.tolist(),ratios=report(times.cpu()))),flush=True)


if __name__=='__main__':
    torch.set_num_threads(1);torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
    try:gate()
    finally:dist.destroy_process_group()
