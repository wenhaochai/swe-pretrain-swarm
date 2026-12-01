"""Isolated full-width tile peaks, then full-vocabulary reduced-model matched updates."""
import hashlib,json,os,resource,statistics,subprocess,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from paired_ce import ce_chunk
from subtile_ce import subtile_ce

def digest(tensors):
    d=hashlib.sha256()
    for v in tensors:d.update(memoryview(v.detach().reshape(-1).contiguous().view(torch.uint8).numpy()).cast('B'))
    return d.hexdigest()

seed=5334;torch.set_num_threads(1);torch.manual_seed(seed);fns=(ce_chunk,subtile_ce)
if len(sys.argv)>1:
    k=int(sys.argv[1]);n=256;W=torch.randn(128256,512,dtype=torch.bfloat16);h=torch.randn(n,512,dtype=torch.bfloat16);y=torch.randint(len(W),(n,));w=torch.rand(n);out=h.new_empty(n,len(W));inv=w.sum().reciprocal();start=time.perf_counter();l=fns[k](h,W,y,w,inv,out);t=time.perf_counter()-start;peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    print(json.dumps(dict(digest=digest([l,out]),peak_MiB=peak,seconds=t)))
else:
    rows=[json.loads(subprocess.check_output([sys.executable,'-I','-B',str(Path(__file__).resolve()),str(k)],text=True)) for k in (0,1)];print(rows,flush=True);assert rows[0]['digest']==rows[1]['digest']
    import numpy as np
    from train import M,TrainNet,MuonH
    c=dict(M.CONFIG,hidden=32,inter=64,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=16,sliding_window_size=32,checkpoint_loop=False);T=258;data=np.memmap('/data/train/tokens.bin',np.uint32,'r');xs=[torch.from_numpy(data[o:o+T].astype(np.int64))[None] for o in np.random.default_rng(seed).integers(len(data)-T+1,size=6)]
    def run(rev):
        torch.manual_seed(seed);m=TrainNet(c);m.net.init_weights(seed);opt=MuonH(m.net);m.check=None;trace=[];dt=[]
        for i,ids in enumerate(xs):
            k=int(i%4 in (1,2))^rev;m.fn=fns[k];cu,mx=M.doc_boundaries(ids);start=time.perf_counter();m.zero_grad(set_to_none=True);l=m(ids,cu,mx);l.backward();mid=time.perf_counter();trace.append((l.item(),digest(p.grad for p in m.parameters() if p.grad is not None)));start2=time.perf_counter();opt.step(.006,.002);dt.append((k,mid-start+time.perf_counter()-start2))
        return trace,digest(m.state_dict().values()),dt
    a,b=run(0),run(1);assert a[:2]==b[:2];ratios=[y/x if k else x/y for (k,x),(_,y) in zip(a[2][2:],b[2][2:])];print('model',a[1],'matched step ratios',ratios,'median',statistics.median(ratios))
