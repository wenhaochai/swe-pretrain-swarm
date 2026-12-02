"""Test whether replaying the private seed is a complete model restore in this trainer."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE))
from check_reset import JOB,digest,worker


def poison(smoke):
    import torch
    sys.path.insert(0,str(JOB));import train as tr
    rows=[]
    for seed in (54,55):
        m=tr.M.Inkling2Mini(dict(tr.M.CONFIG,**smoke.CFG));m.init_weights(seed);s=m.state_dict();refs={k:digest(v) for k,v in s.items()};assert all(torch.isfinite(v).all() for v in s.values())
        for v in s.values():v.fill_(float('nan'))
        rng=torch.get_rng_state().clone();m.init_weights(seed);assert torch.equal(torch.get_rng_state(),rng)
        missing=[k for k,v in s.items() if not torch.isfinite(v).all()];different=[k for k,v in s.items() if digest(v)!=refs[k]]
        rows.append(dict(seed=seed,tensors=len(s),logical_bytes=sum(v.nbytes for v in s.values()),missing=missing,different=different));print(rows[-1],flush=True)
    return rows


def trial(smoke,root,rank):
    sys.path.insert(0,str(JOB));import train as tr
    import torch
    observations=[]
    def observe(model):observations.append(digest(model.state_dict()))
    def restore(model,seed):
        observe(model);rng=torch.get_rng_state().clone();model.init_weights(seed);assert torch.equal(torch.get_rng_state(),rng);observe(model)
    tr._observe=observe;tr._restore=restore;src=inspect.getsource(tr.train_main)
    for old,new in [('init_model = {k: v.clone() for k, v in model.state_dict().items()}','_observe(model)'),('model.load_state_dict(init_model)','_restore(model,args.seed)'),('del init_model','pass')]:
        assert src.count(old)==1;src=src.replace(old,new)
    env={};exec(src,vars(tr),env);tr.train_main=env['train_main'];worker(root,'warm',rank,smoke)
    with (root/'warm'/f'replay{rank}.json').open('x') as f:json.dump(observations,f)


def main(smoke,sd,out):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    controls=poison(smoke);assert not any(r['different'] for r in controls),'initializer is incomplete: do not assume seed replay'
    root=Path(tempfile.mkdtemp(prefix='sr54-seed-replay-'));print('artifacts',root,flush=True);smoke.fixture(root/'data');ps=[]
    with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    for rank in range(2):
        env=dict(os.environ,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (root/f'worker-{rank}.log').open('x') as f:ps.append(subprocess.Popen(['taskset','-c',str(sorted(os.sched_getaffinity(0))[rank]),sys.executable,'-IB',__file__,str(sd),str(root),str(rank)],env=env,stdout=f,stderr=subprocess.STDOUT))
    assert [p.wait(timeout=500) for p in ps]==[0,0],root
    def read(n):return json.loads((root/'warm'/n).read_text())
    obs=read('replay0.json');assert obs==read('replay1.json') and obs[0]!=obs[1] and obs[0]==obs[2]
    ref=json.loads((HERE/'reset.json').read_text());a,b=read('rank0.json'),read('rank1.json');assert a['rows']==b['rows'] and a['rows'][4:]==ref['replica_states']
    for i,r in enumerate((a,b)):assert r['batches'][:4]==ref['rank_batches'][i][:4] and r['batches'][4:]==ref['rank_batches'][i]
    logs=[[r[k] for k in ('step','arm','loss','lr_factor')] for r in map(json.loads,(root/'warm'/'train_log.jsonl').read_text().splitlines())];assert logs==ref['rank_zero_logs']
    ck=hashlib.sha256((root/'warm'/'model.pt').read_bytes()).hexdigest();assert ck==ref['checkpoint_sha256']
    with out.open('x') as f:json.dump(dict(poison=controls,initial_warm_replay=obs,logs=logs,measured_states=a['rows'][4:],checkpoint=ck),f,indent=1)
    print('PASS: exact restored state, eight updates and checkpoint',ck,flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    sd=Path(sys.argv[1]).resolve();sys.path.insert(0,str(sd));import smoke_test as smoke
    if len(sys.argv)==4:trial(smoke,Path(sys.argv[2]),int(sys.argv[3]))
    else:main(smoke,sd,Path(sys.argv[2]))
