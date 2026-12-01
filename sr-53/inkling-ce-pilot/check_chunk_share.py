"""Synchronous CPU only: nested wall/process clocks for the paired pilot's switchable chunk."""
import hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));sys.path.append('/task')
from train import TrainNet,M,MuonH,ExplicitCE,kernels

seed=5327;torch.set_num_threads(1);data=np.memmap('/data/train/tokens.bin',np.uint32,'r')
offsets=np.random.default_rng(seed).integers(len(data)-258+1,size=6)
c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False)
def clock():return np.array([time.perf_counter(),time.process_time()])

def run(T,k,profile):
    torch.manual_seed(seed);m=TrainNet(c);m.net.init_weights(seed);opt=MuonH(m.net)
    fn=kernels(torch.device('cpu'))[k];m.fn=fn;m.check=None;tot=np.zeros((3,2));losses=[]
    for i,o in enumerate(offsets):
        ids=torch.from_numpy(data[o:o+T].astype(np.int64))[None];cu,mx=M.doc_boundaries(ids);inner=np.zeros(2);calls=0
        def wrapped(*args):
            nonlocal calls,inner
            t=clock();v=fn(*args);inner+=clock()-t;calls+=1;return v
        start=clock();m.zero_grad(set_to_none=True)
        if profile:
            h=m.net.hidden(ids.flatten(),cu,mx).view(*ids.shape,-1);x=h[:,:-1].reshape(-1,h.size(-1));y=ids[:,1:].flatten()
            t=clock();loss=ExplicitCE.apply(x,m.net.lm_head.weight,y,wrapped,None);ce=clock()-t
            assert calls==(T-2)//256+1
        else:loss=m(ids,cu,mx)
        loss.backward();opt.step(.006,.002);step=clock()-start;losses.append(loss.item())
        if profile and i>=2:tot+=np.stack([inner,ce,step])
    d=hashlib.sha256()
    for v in m.state_dict().values():d.update(v.detach().contiguous().numpy().tobytes())
    return losses,d.hexdigest(),tot

for T in (64,258):
    baseline=run(T,0,False)
    for k in ((0,1) if T==64 else (1,0)):
        losses,digest,tot=run(T,k,True);assert (losses,digest)==baseline[:2]
        print(json.dumps(dict(T=T,arm=('reference','indexed')[k],timed_steps=4,order=['inner','all_ce_forward','step'],wall_s=tot[:,0].tolist(),cpu_s=tot[:,1].tolist(),inner_share=(tot[0]/tot[2]).tolist(),model_hash=digest)),flush=True)
