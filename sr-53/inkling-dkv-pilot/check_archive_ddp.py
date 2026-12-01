"""Replay trusted checkout on Gloo only after checking all archived source bytes."""
import hashlib,json,math,os,socket,subprocess,sys,tarfile,tempfile
from pathlib import Path
import torch
src=Path(__file__).resolve().parent;archive=Path(sys.argv[1]);names=set('train model optim indexed_ce paired_ce dkv_gpu_gate interior_gpu_gate interior_oracle'.split());names={n+'.py' for n in names}
assert hashlib.sha256(archive.read_bytes()).hexdigest()=='beb5ed5b05cf6a3ee2633f1b9b6b9e1d78788f94f7837f7160445062cf2c2af9'
with tarfile.open(archive) as f:
    members=f.getmembers();assert len(members)==len(names) and {m.name for m in members}==names
    for m in members:assert m.isfile() and (src/m.name).read_bytes()==f.extractfile(m).read()
print('eight archived sources identical; executing checkout',flush=True)
env=dict(os.environ,GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');torch.set_num_threads(1)
schedule=[4,8]+[4]*4+[8]*8+[4]*4
with tempfile.TemporaryDirectory() as tmp:
    results=[]
    for control in (True,False):
        out=Path(tmp)/('control' if control else 'mixed')
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        cmd=[sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(src/'train.py'),'--cpu-smoke','--data','/data','--out',str(out),'--seed','5361']
        subprocess.run(cmd+(['--reference-only'] if control else []),check=True,env=env)
        clock=[json.loads(l) for l in (out/'clock.jsonl').read_text().splitlines()];assert clock[0]['world_size']==2 and [r['step'] for r in clock[1:]]==list(range(1,19))
        summary=json.loads((out/'dkv_timing.json').read_text());rows=summary['steps'];assert summary['complete_cycles']==1 and [r['step'] for r in rows]==list(range(18))
        assert [r['arm'] for r in rows]==[('four' if n==4 else 'eight') for n in schedule] and [r['dkv_warps'] for r in rows]==([4]*18 if control else schedule)
        losses=[r['loss'] for r in rows];assert all(map(math.isfinite,losses));results.append((losses,torch.load(out/'model.pt',weights_only=True)))
    (a,x),(b,y)=results;assert a==b and x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x);print('two ranks, exact rank-0 losses and final model tensors',len(a),len(x))
