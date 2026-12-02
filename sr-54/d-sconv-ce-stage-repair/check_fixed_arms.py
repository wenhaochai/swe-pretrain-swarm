"""Matched fixed-arm updates: distinguish numerical drift from warmup effects."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from check_reset import JOB,worker

ARMS=('d4_base','d4_sconv','d4_ce','d4_both')


def parent(smoke,smoke_dir,out):
    root=Path(tempfile.mkdtemp(prefix='sr54-fixed-arms-'));print('artifacts',root,flush=True);smoke.fixture(root/'data')
    def read(arm,rank):return json.loads((root/arm/'cold'/f'rank{rank}.json').read_text())
    def log(arm):return [json.loads(s) for s in (root/arm/'cold'/'train_log.jsonl').read_text().splitlines()]
    def ck(arm):return hashlib.sha256((root/arm/'cold'/'model.pt').read_bytes()).hexdigest()
    rows=[]
    for arm in ARMS:
        trial=root/arm;trial.mkdir();(trial/'data').symlink_to(root/'data',target_is_directory=True)
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        ps=[]
        for rank in range(2):
            env=dict(os.environ,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            cmd=['taskset','-c',str(sorted(os.sched_getaffinity(0))[rank]),sys.executable,'-IB',__file__,str(smoke_dir),str(trial),str(rank)]
            with (trial/f'worker-{rank}.log').open('x') as f:ps.append(subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT))
        for p in ps:assert p.wait(timeout=450)==0,trial
        a,b=read(arm,0),read(arm,1); assert a['rows']==b['rows'] and a['batches']!=b['batches']
        for rank in range(2):assert read(arm,rank)['batches']==read(ARMS[0],rank)['batches']
        baseline=read(ARMS[0],0)['rows']; trace=log(arm); control=log(ARMS[0]); assert len(trace)==len(control)==len(baseline)==8
        assert all(r['arm']==arm and r['lr_factor']==c['lr_factor'] and r['step']==c['step'] for r,c in zip(trace,control,strict=True))
        diffs={k:[i for i,(x,y) in enumerate(zip(baseline,a['rows'],strict=True),1) if x[k]!=y[k]] for k in ('model','optimizer')}
        diffs['rank_zero_loss']=[r['step'] for r,c in zip(trace,control,strict=True) if r['loss']!=c['loss']]
        row=dict(arm=arm,steps_different_from_stock=diffs,replicas_equal=True,checkpoint=ck(arm),losses=[r['loss'] for r in trace],states=a['rows']);rows.append(row);print(arm,diffs,flush=True)
    with out.open('x') as f:json.dump(dict(scope='synthetic CPU Gloo, fixed arm, measured updates only',rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    smoke_dir=Path(sys.argv[1]).resolve();sys.path.insert(0,str(smoke_dir));import smoke_test as smoke
    if len(sys.argv)==4:
        trial=Path(sys.argv[2]);assert trial.name in ARMS
        sys.path.insert(0,str(JOB));import train;train.CYCLE=(trial.name,)*8
        worker(trial,'cold',int(sys.argv[3]),smoke)
    else:parent(smoke,smoke_dir,Path(sys.argv[2]))
