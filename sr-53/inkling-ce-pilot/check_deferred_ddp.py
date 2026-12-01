"""Compare complete post-DDP gradients of indexed explicit CE versus deferred dW."""
import hashlib,json,os,sys,tempfile
from pathlib import Path
import numpy as np
import torch
from torch import distributed as dist
sys.path.insert(0,str(Path(__file__).resolve().parent));import train as P
from paired_ce import ExplicitCE,ce_chunk
from deferred_dw import DeferredDW


def digest(tree):
    h=hashlib.sha256()
    def walk(x):
        if torch.is_tensor(x):
            h.update(repr((str(x.dtype),tuple(x.shape))).encode());h.update(memoryview(x.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
        elif isinstance(x,dict):
            for k,v in x.items():h.update(repr(k).encode());walk(v)
        elif isinstance(x,(tuple,list)):
            for v in x:walk(v)
        else:h.update(repr(x).encode())
    walk(tree);return h.hexdigest()


def worker(rank,root):
    torch.set_num_threads(1);seed=5333;T=258;world=2
    dist.init_process_group('gloo',init_method='file://'+root+'/rdzv',rank=rank,world_size=world)
    c=dict(P.M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
    data=np.memmap('/data/train/tokens.bin',np.uint32,'r');xs=[torch.from_numpy(data[i+rank*T:i+(rank+1)*T].astype(np.int64))[None] for i in np.random.default_rng(seed).integers(len(data)-world*T+1,size=6)]
    def run(cls):
        torch.manual_seed(seed);P.ExplicitCE=cls;m=P.TrainNet(c);m.net.init_weights(seed);opt=P.MuonH(m.net);m.fn=ce_chunk;m.check=None
        ddp=torch.nn.parallel.DistributedDataParallel(m,gradient_as_bucket_view=True);losses=[];grads=[]
        for ids in xs:
            cu,mx=P.M.doc_boundaries(ids);m.zero_grad(set_to_none=True);loss=ddp(ids,cu,mx);loss.backward();losses.append(loss.item());grads.append(digest({n:p.grad for n,p in m.named_parameters()}));opt.step(.006,.002)
        return losses,grads,digest(m.state_dict()),digest(opt.state_dict())
    a=run(ExplicitCE);b=run(DeferredDW);assert a==b
    peer=[None]*world;dist.all_gather_object(peer,a);assert peer[0][1:]==peer[1][1:] and peer[0][0]!=peer[1][0]
    if rank==0:print(json.dumps(dict(steps=len(a[0]),rank_losses=[x[0] for x in peer],model=a[2],optimizer=a[3])),flush=True)
    dist.destroy_process_group()

if __name__=='__main__':
    os.environ['GLOO_SOCKET_IFNAME']='lo'
    with tempfile.TemporaryDirectory() as root:torch.multiprocessing.start_processes(worker,args=(root,),nprocs=2,start_method='fork')
