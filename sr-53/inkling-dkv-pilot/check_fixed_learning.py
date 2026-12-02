"""Verified source-only archive, two CPU ranks, fixed train-only windows before/after."""
import hashlib,json,os,subprocess,sys,tarfile,tempfile
from pathlib import Path
import numpy as np
import torch
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));import model as M
archive=Path(sys.argv[1]);assert hashlib.sha256(archive.read_bytes()).hexdigest()=='12ea76a8fe46ca6719fcae5b17c1d49e03da61499dca91e684caaa8937697134'
names=set('train model optim indexed_ce paired_ce interior_gpu_gate interior_oracle dkv_gpu_gate rank_guard'.split());names={n+'.py' for n in names}
with tarfile.open(archive) as tar:
    ms=tar.getmembers();assert len(ms)==len(names) and {m.name for m in ms}==names
    for m in ms:assert m.isfile() and tar.extractfile(m).read()==(src/m.name).read_bytes()
seed=5372;t=32;world=2;torch.set_num_threads(1);data=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32)
rng=np.random.default_rng(seed);seen=[j for _ in range(18) for i in [int(rng.integers(len(data)-t*world+1))] for j in (i,i+t)]
rng=np.random.default_rng(seed+1);hold=[]
while len(hold)<len(seen):
    i=int(rng.integers(len(data)-t+1))
    if all(abs(i-j)>=t for j in seen+hold):hold.append(i)

def losses(model,idx):
    res=[]
    for i in idx:
        x=torch.tensor(data[i:i+t].astype(np.int64))[None];logits=model.logits(x)[0,:-1];res.append(torch.nn.functional.cross_entropy(logits.float(),x[0,1:]).item())
    return np.array(res)

with tempfile.TemporaryDirectory() as tmp:
    env=dict(os.environ,GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NANOTB_MODE='speedrun');env.pop('NANOTB_TRAIN_SECONDS',None)
    import socket
    with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    subprocess.run([sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(src/'train.py'),'--cpu-smoke','--data','/data','--out',tmp,'--seed',str(seed)],env=env,check=True,timeout=600)
    out=Path(tmp);timing=json.loads((out/'dkv_timing.json').read_text());rows=timing['steps'];assert timing['complete_cycles']==1 and [r['step'] for r in rows]==list(range(18)) and [r['dkv_warps'] for r in rows]==[4,8]+[4]*4+[8]*8+[4]*4
    saved=M.load(tmp,'cpu').eval();c=json.loads((out/'config.json').read_text())['model'];torch.manual_seed(seed);net=M.Inkling2Mini(c);net.init_weights(seed);initial=M._M(net,saved.tok,torch.device('cpu'),saved.context).eval()
    for label,idx in [('seen',seen),('disjoint',hold)]:
        a=losses(initial,idx);b=losses(saved,idx);assert np.isfinite(a).all() and np.isfinite(b).all()
        if label=='seen':assert abs(a[0]-rows[0]['loss'])<2e-5,(a[0],rows[0])
        print(json.dumps(dict(panel=label,windows=len(idx),targets=len(idx)*(t-1),initial=a.mean(),saved=b.mean(),delta=(b-a).mean(),improved=int((b<a).sum()))),flush=True)
