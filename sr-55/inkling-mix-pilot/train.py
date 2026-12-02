"""From-scratch Group D Inkling step-timing screen; only the message mix varies."""
import argparse,json,os,shutil,statistics,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.append(os.environ.get('NANOTB_ROOT','/task'))
from nanotb import clock
import model as M
from optim import MuonH
from ordered_mix import message_attn_res_all as ordered


class TrainNet(torch.nn.Module):
    def __init__(self,c):
        super().__init__();self.net=M.Inkling2Mini(c)

    def forward(self,ids,cu,mx):
        h=self.net.hidden(ids.flatten(),cu,mx).view(*ids.shape,-1)
        def ce(x,y):
            logits=F.linear(x,self.net.lm_head.weight.bfloat16()).float()
            return F.cross_entropy(logits,y,reduction='sum')
        x=h[:,:-1].reshape(-1,h.size(-1));y=ids[:,1:].flatten()
        return sum(checkpoint(ce,x[i:i+256],y[i:i+256],use_reentrant=False) for i in range(0,len(y),256))/len(y)


def main():
    start=time.monotonic();p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--cpu-smoke',action='store_true');a=p.parse_args()
    world=int(os.environ.get('WORLD_SIZE',1));rank=int(os.environ.get('RANK',0));local=int(os.environ.get('LOCAL_RANK',0))
    device=torch.device('cpu' if a.cpu_smoke else f'cuda:{local}')
    if a.cpu_smoke: torch.set_num_threads(1)
    else: torch.cuda.set_device(device)
    if world>1: dist.init_process_group('gloo' if a.cpu_smoke else 'nccl')
    def agree(flag):
        value=torch.tensor(flag,device=device)
        if world>1: dist.broadcast(value,src=0)
        return value.item()

    a.out.mkdir(parents=True,exist_ok=True)
    failed=0
    try: clock.init(str(a.out))
    except OSError:
        traceback.print_exc();failed=1
    if agree(failed): raise RuntimeError('rank 0 clock init failed')
    torch.manual_seed(a.seed)
    T=32 if a.cpu_smoke else 2048
    c=dict(M.CONFIG);c.update(dict(hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False) if a.cpu_smoke else {})
    wrap=TrainNet(c).to(device);wrap.net.init_weights(a.seed);opt=MuonH(wrap.net)
    run=torch.nn.parallel.DistributedDataParallel(wrap,device_ids=None if a.cpu_smoke else [local],gradient_as_bucket_view=True) if world>1 else wrap
    tokens=np.memmap(a.data/'train'/'tokens.bin',dtype=np.uint32,mode='r');rng=np.random.default_rng(a.seed)
    reference=M.message_attn_res_all; rows=[];step=0
    while True:
        off=int(rng.integers(len(tokens)-T*world+1))+rank*T
        ids=torch.from_numpy(tokens[off:off+T].astype(np.int64)).view(1,T).to(device);cu,mx=M.doc_boundaries(ids)
        # Warm up both paths, then ABBA blocks of four steps. Exclude partial cycles in analysis.
        arm=('reference','ordered')[step%2] if step<2 else ('reference','ordered','ordered','reference')[((step-2)//4)%4]
        M.message_attn_res_all=reference if arm=='reference' else ordered
        wrap.zero_grad(set_to_none=True);clock.start();t=time.monotonic();loss=run(ids,cu,mx);loss.backward();opt.step(.006,.002)
        try: go=clock.stop()
        except OSError:  # rank 0 clock-file write follows the internal broadcast
            traceback.print_exc();failed=1;go=False
        dt=time.monotonic()-t
        metric=torch.tensor(dt,device=device,dtype=torch.float64)
        if world>1: dist.all_reduce(metric,op=dist.ReduceOp.MAX)
        rec=dict(step=step,arm=arm,step_s=metric.item(),loss=loss.item());rows.append(rec)
        if rank==0:
            try: print(json.dumps(rec),flush=True)
            except Exception:
                traceback.print_exc();failed=1
        step+=1
        stop=agree(-1 if failed else int(not go or (step>=4 if a.cpu_smoke else time.monotonic()-start>=540)))
        if stop<0: raise RuntimeError('rank 0 step reporting failed')
        if stop: break
    if rank==0:
        try:
            torch.save(wrap.net.state_dict(),a.out/'model.pt');(a.out/'config.json').write_text(json.dumps(dict(model=c)))
            shutil.copyfile(a.data/'tokenizer'/'tokenizer.json',a.out/'tokenizer.json')
            used=rows[2:2+(max(0,len(rows)-2)//16)*16];speeds={k:1/statistics.median(r['step_s'] for r in used if r['arm']==k) for k in ('reference','ordered')} if used else {}
            (a.out/'mix_timing.json').write_text(json.dumps(dict(steps=rows,complete_cycles=len(used)//16,steps_per_second=speeds)))
        except Exception:
            traceback.print_exc();failed=1
    failed=agree(failed)
    if world>1: dist.destroy_process_group()
    if failed: raise RuntimeError('rank 0 checkpoint write failed')

if __name__=='__main__':main()
