"""Benchmark the pilot's B1 delivery, then compare real two-rank optimizer runs."""
import hashlib,json,os,socket,statistics,subprocess,sys,tempfile,time
from pathlib import Path
import numpy as np
import torch
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));import train
parent=Path(sys.argv[1]).resolve();prior=parent/'train.py';assert hashlib.sha256(prior.read_bytes()).hexdigest()=='77f797fbf94b062494b691f1279415feee975bd77db14bf33913b0c57a6360a7'
assert hashlib.sha256((src/'host_boundaries.py').read_bytes()).hexdigest()=='17d2f0bebacb72c756c34592e2d82ec3cbb10f4d1ff201cd98c053a615c1dbb9'
assert 'ids=torch.from_numpy(tokens[off:off+T].astype(np.int64)).view(1,T).to(device);cu,mx=M.doc_boundaries(ids)' in prior.read_text()
for name in ('model','optim','paired_ce','indexed_ce','rank_guard'):assert (parent/(name+'.py')).read_bytes()==(src/(name+'.py')).read_bytes()
torch.set_num_threads(1);device=torch.device('cpu');tokens=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32);T=2048

def old(tokens,off,T,device):
    ids=torch.from_numpy(tokens[off:off+T].astype(np.int64)).view(1,T).to(device);cu,mx=train.M.doc_boundaries(ids);return ids,cu,mx

def check(data,offset,width):
    a,cu,mx=old(data,offset,width,device);b,cv,my=train.deliver(data,offset,width,device);assert torch.equal(a,b) and torch.equal(cu,cv) and cv.dtype==cu.dtype==torch.int32 and mx==my
    return len(cu)-1
for n in (1,2,3,32,2048):
    for mask in (np.zeros(n,bool),np.ones(n,bool),np.arange(n)%2==0,np.arange(n)==n-1):check(np.where(mask,train.M.EOS_ID,0).astype(np.uint32),0,n)
for seed in (5378,5379):
    offsets=(np.random.default_rng(seed).integers(len(tokens)-8*T+1,size=(32,1))+T*np.arange(8)).flatten();nd=[check(tokens,off,T) for off in offsets];times=[[],[]]
    for k in range(10):
        for i in ((0,1) if k%2==0 else (1,0)):
            fn=(old,train.deliver)[i];start=time.perf_counter()
            for off in offsets:fn(tokens,off,T,device)
            if k>=2:times[i].append((time.perf_counter()-start)*1e6/len(offsets))
    print(json.dumps(dict(seed=seed,single=nd.count(1),windows=len(nd),max_docs=max(nd),parent_us=statistics.median(times[0]),candidate_us=statistics.median(times[1]),paired_ratio=statistics.median(a/b for a,b in zip(*times)))),flush=True)

env=dict(os.environ,NANOTB_MODE='speedrun',GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');env.pop('NANOTB_TRAIN_SECONDS',None)
with tempfile.TemporaryDirectory() as tmp:
    dirs=[];losses=[]
    for recipe in (parent,src):
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        out=Path(tmp)/str(len(dirs));dirs.append(out)
        cmd=[sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(recipe/'train.py'),'--cpu-smoke','--data','/data','--out',str(out),'--seed','5378']
        p=subprocess.run(cmd,env=env,capture_output=True,text=True,timeout=240)
        if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-6000:])
        rows=json.loads((out/'dkv_timing.json').read_text())['steps'];assert len(rows)==18 and [r['dkv_warps'] for r in rows]==[4,8]+[4]*4+[8]*8+[4]*4;losses.append([r['loss'] for r in rows])
    a,b=[torch.load(out/'model.pt',weights_only=True) for out in dirs];assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a) and losses[0]==losses[1] and np.isfinite(losses).all();print('18 exact rank-zero losses and',len(a),'exact saved model tensors',flush=True)
