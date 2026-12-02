"""Fixed-depth only. Test parent zero-gradient control vs static exclusion on real main-train crops."""
import hashlib,importlib.util,os,socket,sys,time,multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from torch import distributed as dist
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));from train import TrainNet,reference,M
from optim import MuonH,freeze_unused_cross_pass

def worker(rank,port,path):
    os.environ['GLOO_SOCKET_IFNAME']='lo';torch.set_num_threads(1);dist.init_process_group('gloo',init_method=f'tcp://127.0.0.1:{port}',rank=rank,world_size=2)
    spec=importlib.util.spec_from_file_location('parent_opt',path);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    tokens=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32);rng=np.random.default_rng(5377);starts=rng.integers(len(tokens)-64+1,size=2)+rank*32
    try:
        for passes in (1,3):
            c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False,loop_num_passes=passes)
            def make():
                torch.manual_seed(5377);net=TrainNet(c);net.net.init_weights(5377);net.fn=reference;net.check=None;return net
            base=make();cand=make();freeze_unused_cross_pass(cand.net);inactive={n:p.detach().clone() for n,p in cand.named_parameters() if not p.requires_grad};assert len(inactive)==(73 if passes==1 else 0)
            a=old.MuonH(base.net);b=MuonH(cand.net);ddp=torch.nn.parallel.DistributedDataParallel(cand,gradient_as_bucket_view=True)
            # Independent parent reduction, skipping absent gradients until optimizer entry.
            for step,start in enumerate(starts):
                ids=torch.tensor(tokens[start:start+32].astype(np.int64))[None];cu,mx=M.doc_boundaries(ids);base.zero_grad(set_to_none=True);ddp.zero_grad(set_to_none=True)
                la=base(ids,cu,mx);lb=ddp(ids,cu,mx);assert torch.equal(la,lb);la.backward();lb.backward()
                assert {n for n,p in base.named_parameters() if p.grad is None}==inactive.keys()
                for (n,p),(m,q) in zip(base.named_parameters(),cand.named_parameters(),strict=True):
                    assert n==m
                    if n in inactive:assert q.grad is None;continue
                    dist.all_reduce(p.grad);p.grad.div_(2);assert torch.equal(p.grad,q.grad),n
                if passes==1 and step==0:
                    try:old.clip_([p.grad for p in a.muon],1.)
                    except TypeError as exc:assert 'NoneType' in str(exc);print('parent missing gradient:',str(exc),flush=True) if rank==0 else None
                    else:raise AssertionError('parent unexpectedly accepted absent gradients')
                for n,p in base.named_parameters():
                    if n in inactive:p.grad=torch.zeros_like(p)
                sa=a.step(.006,.002);sb=b.step(.006,.002)
                for key in sa:assert torch.equal(sa[key],sb[key]),key
                for n,q in cand.named_parameters():
                    ref=inactive[n] if n in inactive else base.get_parameter(n);assert torch.equal(ref,q),n
                if rank==0:print('passes',passes,'step',step+1,'inactive',len(inactive),'active',len(list(cand.parameters()))-len(inactive),'loss',lb.item(),flush=True)
            del ddp,a,b,base,cand
    finally:dist.destroy_process_group()

if __name__=='__main__':
    path=Path(sys.argv[1]).resolve();assert hashlib.sha256(path.read_bytes()).hexdigest()=='005e4536479fa387047ba2cdc7d47b333f75af0ce63aa05a78b781162eb965a3'
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    ps=[mp.get_context('fork').Process(target=worker,args=(i,port,path)) for i in range(2)]
    try:
        for p in ps:p.start()
        end=time.monotonic()+120
        for p in ps:p.join(max(0,end-time.monotonic()))
        assert all(p.exitcode==0 for p in ps),[p.exitcode for p in ps]
    finally:
        for p in ps:
            if p.is_alive():p.kill();p.join()
