"""[A][15m] runtime-fitted BPE, sparse tool-call-weighted CE, +2/+3 MTP, late SWA."""
import time
START = time.monotonic()  # before heavy imports, tokenizer, NCCL, preflight or data setup
import argparse, datetime, json, os, sys
from pathlib import Path
os.environ.setdefault('RAYON_NUM_THREADS','8')
sys.path[:0] = [str(Path(__file__).resolve().parent), '/task']
import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from nanotb import clock
from model import Net
from codec import CopyTikTok
from data import SourceDecoder, fit_copy_tokenizer, shard, Windows


def root_work(label, rank, world, fn):
    error = [None]
    if rank == 0:
        try:
            fn()
        except Exception as exc:
            import traceback
            traceback.print_exc()
            error[0] = f'{type(exc).__name__}: {exc}'
    if world > 1:
        dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise RuntimeError(f'{label} failed on rank 0: {error[0]}')


def run(a):
    rank, local, world = (int(os.environ.get(k,v)) for k,v in [('RANK',0),('LOCAL_RANK',0),('WORLD_SIZE',1)])
    cuda=torch.cuda.is_available(); device=torch.device('cuda',local) if cuda else torch.device('cpu')
    if cuda: torch.cuda.set_device(device)
    if world>1:
        dist.init_process_group('nccl' if cuda else 'gloo', timeout=datetime.timedelta(seconds=120),
                                **({'device_id':device} if cuda else {}))
    torch.manual_seed(a.seed); torch.set_num_threads(1)
    root=Path(a.out); root.mkdir(parents=True,exist_ok=True)
    tiny=a.smoke
    c=dict(vocab=1024 if tiny else 32768,dim=64 if tiny else 512,heads=4 if tiny else 8,
           inter=192 if tiny else 1536,layers=8,context=128 if tiny else 32768,
           scale_residual_init=not a.control)
    T,B=(128,2) if tiny else (4096,2)
    def optimizer(net):
        return torch.optim.AdamW(net.parameters(), lr=.001, betas=(.9,.95),weight_decay=.05,fused=cuda)
    if cuda:  # cold kernel/peak-B,T check on disposable weights, before retokenization
        with torch.random.fork_rng(devices=[local]):
            probe=Net(c).to(device); opt=optimizer(probe)
            x=torch.randint(c['vocab'],(B,T+3),device=device); p=torch.arange(T//4,device=device).repeat(B,1)
            with torch.autocast('cuda',dtype=torch.bfloat16): loss=probe(x,p)
            loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast('cuda',dtype=torch.bfloat16):
                test=probe.head(probe.hidden(torch.zeros((1,c['context']),dtype=torch.long,device=device)))
                if not torch.isfinite(test[:,-1]).all(): raise RuntimeError('nonfinite peak-context preflight')
                del test
            torch.cuda.synchronize(); del probe,opt,x,p,loss
            torch.cuda.empty_cache()
    src=np.memmap(Path(a.data)/'train/tokens.bin',dtype=np.uint32,mode='r')
    offsets=np.load(Path(a.data)/'train/offsets.npy',allow_pickle=False)
    dec=SourceDecoder(str(Path(a.data)/'tokenizer/tokenizer.json'))
    tokfile=str(root/'tokenizer.json')
    def fit_tokenizer():
        tok=fit_copy_tokenizer(src,offsets,dec,c['vocab'],8 if tiny else 1024,a.seed,
                               slice_toks=512 if tiny else 2048,max_mb=4 if tiny else 8)
        tok.save(tokfile)
    root_work('tokenizer',rank,world,fit_tokenizer)
    tok=CopyTikTok.load(tokfile); c['vocab']=tok.vocab_size
    docs=shard(src,offsets,dec,tok,a.seed,rank,world,T,32768 if tiny else 8_388_608)
    data=Windows(docs,tok,a.seed+rank+701)
    net=Net(c).to(device)
    model=DDP(net,device_ids=[local] if cuda else None,broadcast_buffers=False) if world>1 else net
    opt=optimizer(net); clock.init(str(root))
    if world>1: dist.barrier()
    begin=time.monotonic(); setup=begin-START
    # Production: optimizer cutoff at elapsed 600 s, not 600 s after setup.
    # Additional 30 s for torchrun launch, serialization & shutdown, 270 s for score.
    span=min(a.cutoff-setup,clock.budget_seconds()-.5)
    def share(x):
        t=torch.tensor(x if rank==0 else 0.,dtype=torch.float64,device=device)
        if world>1: dist.broadcast(t,0)
        return t.item()
    span=share(span)
    if span<1: raise RuntimeError('setup consumed trainer cutoff')
    root_work('setup log',rank,world,lambda: print(f'setup={setup:.3f}s available={span:.3f}s rank0_docs={len(docs)}',flush=True))
    avg=None; snaps=[]; step=0; last_dt=.1; milestones=(.80,.86,.92,.98); progress=0.
    while True:
        clock.start(); step+=1; st=time.monotonic()
        rows,picks=(torch.from_numpy(x).to(device) for x in data.batch(B,T))
        # Short fixed-step smoke uses the same schedule in update units.
        ratio=min(step/16,1.)*max(.1,min(1.,(1-progress)/.25))
        opt.param_groups[0]['lr']=.001*ratio
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type,dtype=torch.bfloat16,enabled=cuda): loss=model(rows,picks)
        loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True); opt.step()
        if cuda: torch.cuda.synchronize()
        elapsed=time.monotonic()-begin
        wall_progress=elapsed/span
        # Predict one update of headroom to exit by cutoff; rank 0 decides once.
        fin=share(float(elapsed+max(last_dt,time.monotonic()-st)>=span or (a.steps and step>=a.steps)))
        progress=share(max(wall_progress,step/a.steps if a.steps else 0.))
        take=bool(fin or (len(snaps)<len(milestones) and progress>=milestones[len(snaps)]))
        log_step = step==1 or step%50==0 or fin
        if take: snaps.append(step)
        if take or log_step:
            def record_step():
                nonlocal avg
                if take:
                    with torch.no_grad():
                        if avg is None: avg={k:v.detach().clone() for k,v in net.named_parameters()}
                        else:
                            for k,v in net.named_parameters(): avg[k].lerp_(v,1/len(snaps))
                if log_step:
                    print(f'step={step} tokens={step*B*T*world} loss={loss.item():.5f} elapsed={time.monotonic()-START:.2f}s',flush=True)
            root_work('step record',rank,world,record_step)
        go=clock.stop(); last_dt=time.monotonic()-st
        if not go or fin: break
    if world>1: dist.destroy_process_group()
    if rank==0:
        if len(snaps)<2: raise RuntimeError(f'insufficient distinct late SWA states: {snaps}')
        torch.save({k:v.cpu() for k,v in avg.items()},root/'model.pt')
        (root/'config.json').write_text(json.dumps(c))
        stats=dict(seed=a.seed,steps=step,input_tokens=step*B*T*world,swa_steps=snaps,setup_s=setup,
                   planned_loop_s=span,clock_s=clock.total(),trainer_elapsed_s=time.monotonic()-START,
                   parameters=sum(p.numel() for p in net.parameters()),world=world)
        (root/'train_stats.json').write_text(json.dumps(stats)); print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',required=True); p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=0); p.add_argument('--smoke',action='store_true')
    p.add_argument('--control',action='store_true',help='use parent residual projection initialization')
    p.add_argument('--steps',type=int,default=0); p.add_argument('--cutoff',type=float,default=600.)
    a=p.parse_args()
    if a.steps and a.steps<16: p.error('use at least 16 updates for late SWA')
    if not 0<a.cutoff<=600: p.error('cutoff must be in (0,600]')
    run(a)
