"""From-scratch Group D Inkling step-timing screen; only dK/dV warps vary."""
import argparse,json,os,shutil,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append(os.environ.get('NANOTB_ROOT','/task'))
from nanotb import clock
import model as M
from rank_guard import root_status
from host_boundaries import host_boundaries
from optim import MuonH
from paired_ce import ExplicitCE,reference


class TrainNet(torch.nn.Module):
    def __init__(self,c):
        super().__init__();self.net=M.Inkling2Mini(c)

    def forward(self,ids,cu,mx):
        h=self.net.hidden(ids.flatten(),cu,mx).view(*ids.shape,-1)
        x=h[:,:-1].reshape(-1,h.size(-1));y=ids[:,1:].flatten()
        return ExplicitCE.apply(x,self.net.lm_head.weight,y,self.fn,self.check)


def deliver(tokens,off,T,device):
    ids=tokens[off:off+T].astype(np.int64).reshape(1,T)
    cu,mx=host_boundaries(ids,M.EOS_ID)
    return torch.from_numpy(ids).to(device),cu.to(device),mx


def main():
    start=time.monotonic();p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--reference-only',action='store_true');p.add_argument('--cpu-smoke',action='store_true');a=p.parse_args()
    world=int(os.environ.get('WORLD_SIZE',1));rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0))
    device=torch.device('cpu' if a.cpu_smoke else f'cuda:{local}')
    if a.cpu_smoke: torch.set_num_threads(1)
    else: torch.cuda.set_device(device)
    if world>1: dist.init_process_group('gloo' if a.cpu_smoke else 'nccl')
    def init_clock():
        a.out.mkdir(parents=True,exist_ok=True);clock.init(str(a.out))
    root_status(device,'clock init',init_clock)
    if rank!=0:clock.init(str(a.out))
    torch.manual_seed(a.seed)
    if not a.cpu_smoke:
        from dkv_gpu_gate import gate
        gate()
    T=32 if a.cpu_smoke else 2048
    c=dict(M.CONFIG);c.update(dict(hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False) if a.cpu_smoke else {})
    wrap=TrainNet(c).to(device);wrap.net.init_weights(a.seed);opt=MuonH(wrap.net)
    run=torch.nn.parallel.DistributedDataParallel(wrap,device_ids=None if a.cpu_smoke else [local],gradient_as_bucket_view=True) if world>1 else wrap
    tokens=np.memmap(a.data/'train'/'tokens.bin',dtype=np.uint32,mode='r');rng=np.random.default_rng(a.seed)
    wrap.fn=reference if a.cpu_smoke else torch.compile(reference,fullgraph=True,dynamic=False);wrap.check=None;rows=[];step=0
    while True:
        off=int(rng.integers(len(tokens)-T*world+1))+rank*T
        ids,cu,mx=deliver(tokens,off,T,device)
        # Warm up both paths, then ABBA blocks of four steps. Exclude partial cycles in analysis.
        arm=('four','eight')[step%2] if step<2 else ('four','eight','eight','four')[((step-2)//4)%4]
        M.DKV_WARPS=8 if arm=='eight' and not a.reference_only else 4
        wrap.zero_grad(set_to_none=True);clock.start();t=time.monotonic();loss=run(ids,cu,mx);loss.backward();opt.step(.006,.002)
        try:
            go=clock.stop();dt=time.monotonic()-t
        except OSError:
            # clock.jsonl writes follow the clock's own broadcast. Propagate via MAX.
            import traceback
            try:traceback.print_exc()
            except Exception:pass
            go=False;dt=float('inf')
        metric=torch.tensor(dt,device=device,dtype=torch.float64)
        if world>1: dist.all_reduce(metric,op=dist.ReduceOp.MAX)
        elapsed=metric.item()
        if elapsed==float('inf'):raise RuntimeError('clock stop I/O failed')
        def record():
            rec=dict(step=step,arm=arm,dkv_warps=M.DKV_WARPS,step_s=elapsed,loss=loss.item());rows.append(rec);print(json.dumps(rec),flush=True)
            return not go or (step+1>=18 if a.cpu_smoke else time.monotonic()-start>=540)
        stop=root_status(device,'step report',record);step+=1
        if stop:break
    def save():
        torch.save(wrap.net.state_dict(),a.out/'model.pt');(a.out/'config.json').write_text(json.dumps(dict(model=c)))
        shutil.copyfile(a.data/'tokenizer'/'tokenizer.json',a.out/'tokenizer.json')
        used=rows[2:2+(max(0,len(rows)-2)//16)*16];speeds={k:1/statistics.median(r['step_s'] for r in used if r['arm']==k) for k in ('four','eight')} if used else {}
        (a.out/'dkv_timing.json').write_text(json.dumps(dict(steps=rows,complete_cycles=len(used)//16,steps_per_second=speeds)))
    root_status(device,'save',save)

if __name__=='__main__':
    try:main()
    finally:
        if dist.is_initialized():dist.destroy_process_group()
