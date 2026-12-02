"""From-scratch Group D Inkling step-timing screen; only dQ/dRel initialization varies."""
import argparse,json,os,shutil,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append(os.environ.get('NANOTB_ROOT','/task'))
from nanotb import clock
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'inkling-drel-gate'))
import gate as G
import model as M
from rank_guard import root_status
from optim import MuonH
from paired_ce import ExplicitCE,reference


class TrainNet(torch.nn.Module):
    def __init__(self,c):
        super().__init__();self.net=M.Inkling2Mini(c)

    def forward(self,ids,cu,mx):
        h=self.net.hidden(ids.flatten(),cu,mx).view(*ids.shape,-1)
        x=h[:,:-1].reshape(-1,h.size(-1));y=ids[:,1:].flatten()
        return ExplicitCE.apply(x,self.net.lm_head.weight,y,self.fn,self.check)


def select(arms,step,reverse,control):
    phase=step%2 if step<2 else (0,1,1,0)[((step-2)//4)%4]
    slot=phase^int(reverse);route=0 if control else slot
    M._InklingTritonAttn=arms[route]._InklingTritonAttn
    return ('zero','tail')[slot],('zero','tail')[route]


def main():
    start=time.monotonic();p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--parent-model',type=Path,required=True);p.add_argument('--all-parent',action='store_true');p.add_argument('--reverse',action='store_true');p.add_argument('--cpu-smoke',action='store_true');a=p.parse_args()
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
    if not a.cpu_smoke and (world!=8 or dist.get_backend()!='nccl'):raise RuntimeError('requires eight NCCL ranks')
    paths=(a.parent_model,Path(M.__file__))
    if not a.cpu_smoke:G.gate(paths)
    arms=G.agreed(device,'step models',lambda:G.models(paths)) if world>1 else G.models(paths)
    for arm in arms:arm.DKV_WARPS=4
    M.DKV_WARPS=4
    T=32 if a.cpu_smoke else 2048
    c=dict(M.CONFIG);c.update(dict(hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False) if a.cpu_smoke else {})
    wrap=TrainNet(c).to(device);wrap.net.init_weights(a.seed);opt=MuonH(wrap.net)
    run=torch.nn.parallel.DistributedDataParallel(wrap,device_ids=None if a.cpu_smoke else [local],gradient_as_bucket_view=True) if world>1 else wrap
    tokens=np.memmap(a.data/'train'/'tokens.bin',dtype=np.uint32,mode='r');rng=np.random.default_rng(a.seed)
    wrap.fn=reference if a.cpu_smoke else torch.compile(reference,fullgraph=True,dynamic=False);wrap.check=None;rows=[];step=0
    while True:
        arm,route=select(arms,step,a.reverse,a.all_parent)
        start_crop=time.monotonic();off=int(rng.integers(len(tokens)-T*world+1))+rank*T
        ids=torch.from_numpy(tokens[off:off+T].astype(np.int64)).view(1,T).to(device);cu,mx=M.doc_boundaries(ids)
        wrap.zero_grad(set_to_none=True);clock.start();t=time.monotonic();loss=run(ids,cu,mx);loss.backward();opt.step(.006,.002)
        try:
            go=clock.stop();end=time.monotonic();dt=end-t;wall=end-start_crop
        except OSError:
            # clock.jsonl writes follow the clock's own broadcast. Propagate via MAX.
            import traceback
            try:traceback.print_exc()
            except Exception:pass
            go=False;dt=wall=float('inf')
        metric=torch.tensor([dt,wall],device=device,dtype=torch.float64)
        if world>1: dist.all_reduce(metric,op=dist.ReduceOp.MAX)
        elapsed,crop_wall=metric.tolist()
        if elapsed==float('inf'):raise RuntimeError('clock stop I/O failed')
        def record():
            rec=dict(step=step,slot=arm,route=route,dkv_warps=M.DKV_WARPS,step_s=elapsed,crop_step_s=crop_wall,loss=loss.item());rows.append(rec);print(json.dumps(rec),flush=True)
            return not go or (step+1>=18 if a.cpu_smoke else time.monotonic()-start>=540)
        stop=root_status(device,'step report',record);step+=1
        if stop:break
    def save():
        torch.save(wrap.net.state_dict(),a.out/'model.pt');(a.out/'config.json').write_text(json.dumps(dict(model=c)))
        shutil.copyfile(a.data/'tokenizer'/'tokenizer.json',a.out/'tokenizer.json')
        used=rows[2:2+(max(0,len(rows)-2)//16)*16]
        totals={slot:sum(r['step_s'] for r in used if r['slot']==slot) for slot in ('zero','tail')}
        (a.out/'drel_timing.json').write_text(json.dumps(dict(steps=rows,complete_cycles=len(used)//16,slot_seconds=totals)))
    root_status(device,'save',save)

if __name__=='__main__':
    try:main()
    finally:
        if dist.is_initialized():dist.destroy_process_group()
