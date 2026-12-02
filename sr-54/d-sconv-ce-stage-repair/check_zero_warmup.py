"""Detect initial model mutation independently of the loader and optimizer resets."""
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


def trial(smoke,root,arm,rank):
    sys.path.insert(0,str(JOB));import train as tr
    tr._audit_state=[]
    def observe(model):
        sd=model.state_dict();tr._audit_state.append({k:digest(v) for k,v in sd.items()});return digest(sd)
    tr._audit_observe=observe
    src=inspect.getsource(tr.train_main)
    for old,new in [('init_model = {k: v.clone() for k, v in model.state_dict().items()}','initial = _audit_observe(model)'),('model.load_state_dict(init_model)','pass'),('del init_model','pass'),('opt.step(0.0, 0.0, wait)',('opt.step(0.0, 0.0, wait)' if arm=='zero' else 'opt.step(0.001, 0.001, wait)')+'\n        _audit_observe(model)')]:
        assert src.count(old)==1;src=src.replace(old,new)
    env={};exec(src,vars(tr),env);tr.train_main=env['train_main'];worker(root/arm,'warm',rank,smoke)
    base,*sub=tr._audit_state;assert len(sub)==4
    diff=[[k for k in base if base[k]!=s[k]] for s in sub];out=root/arm/'warm'/f'mutation{rank}.json'
    with out.open('x') as f:json.dump(diff,f)


def main(smoke,sd,out):
    root=Path(tempfile.mkdtemp(prefix='sr54-zero-warm-'));print('artifacts',root,flush=True);smoke.fixture(root/'data')
    ref=json.loads((HERE/'reset.json').read_text());rows=[]
    for arm in ('zero','nonzero'):
        t=root/arm;t.mkdir();(t/'data').symlink_to(root/'data',target_is_directory=True)
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        ps=[]
        for rank in range(2):
            env=dict(os.environ,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            with (t/f'worker-{rank}.log').open('x') as f:ps.append(subprocess.Popen(['taskset','-c',str(sorted(os.sched_getaffinity(0))[rank]),sys.executable,'-IB',__file__,str(sd),str(root),arm,str(rank)],env=env,stdout=f,stderr=subprocess.STDOUT))
        assert [p.wait(timeout=500) for p in ps]==[0,0],t
        def read(n):return json.loads((t/'warm'/n).read_text())
        diffs=read('mutation0.json');assert diffs==read('mutation1.json');a,b=read('rank0.json'),read('rank1.json');assert a['rows']==b['rows'];assert all(r['batches'][4:]==ref['rank_batches'][i] for i,r in enumerate((a,b)))
        states=[i for i,(s,r) in enumerate(zip(a['rows'][4:],ref['replica_states'],strict=True),1) if s!=r]
        logs=[json.loads(s) for s in (t/'warm'/'train_log.jsonl').read_text().splitlines()];loss=[r['step'] for r,c in zip(logs,ref['rank_zero_logs'],strict=True) if r['loss']!=c[2]]
        ck=hashlib.sha256((t/'warm'/'model.pt').read_bytes()).hexdigest();rows.append(dict(arm=arm,changed=diffs,state_different=states,loss_different=loss,checkpoint=ck,checkpoint_equal=ck==ref['checkpoint_sha256']));print(arm,[len(x) for x in diffs],states,loss,rows[-1]['checkpoint_equal'],flush=True)
    assert all(rows[1]['changed']) and rows[1]['state_different'] and not rows[1]['checkpoint_equal']
    with out.open('x') as f:json.dump(dict(scope='D64 two-rank synthetic Gloo seed 54',rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    sd=Path(sys.argv[1]).resolve();sys.path.insert(0,str(sd));import smoke_test as smoke
    if len(sys.argv)==5:trial(smoke,Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
    else:main(smoke,sd,Path(sys.argv[2]))
