"""Compare the real four-arm reset with a cold start; two synthetic Gloo ranks."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
JOB=HERE/'job'


def digest(x):
    import torch
    h=hashlib.sha256()
    def visit(v):
        if isinstance(v,torch.Tensor):
            a=v.detach().contiguous().cpu().numpy();h.update(str((a.shape,a.dtype)).encode());h.update(a)
        elif isinstance(v,dict):
            for k,w in v.items():visit(k);visit(w)
        elif isinstance(v,(tuple,list)):
            for w in v:visit(w)
        else:h.update(repr(v).encode()+b'\0')
    visit(x);return h.hexdigest()


def worker(root,mode,rank,smoke):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(54)
    sys.path.insert(0,str(JOB));import train as tr
    tr.M.CONFIG.update(smoke.CFG);tr.M.BOS_ID=smoke.BOS;tr.M.EOS_ID=smoke.EOS
    out=root/mode;rows=[];batches=[];models=[]
    opinit=tr.MuonH.__init__;step=tr.MuonH.step;get=tr.Loader.next
    def init(self,model,*a,**kw):models.append(model);opinit(self,model,*a,**kw)
    def update(self,lr,alr,*a):
        res=step(self,lr,alr,*a);rows.append(dict(lr=lr,model=digest(models[0].state_dict()),optimizer=digest(self.state_dict())));return res
    def batch(self,*a):
        ids,cu,mx=get(self,*a);batches.append(digest((ids,cu,mx,self.uniq)));return ids,cu,mx
    tr.MuonH.__init__=init;tr.MuonH.step=update;tr.Loader.next=batch
    main=tr.train_main
    if mode=='cold':
        src=inspect.getsource(main);old='for arm_name in ("d4_base", "d4_sconv", "d4_ce", "d4_both"):';assert src.count(old)==1
        env={};exec(src.replace(old,'for arm_name in ():'),vars(tr),env);main=env['train_main']
    sys.argv=['train.py','--data',str(root/'data'),'--out',str(out),'--seq_len','32','--batch','2','--steps','8','--max_steps','8','--train_seconds','600','--ar_ab','1','--ce_chunk','17','--bench','0','--log_every','1','--seed','54']
    main();assert len(rows)==len(batches)==(12 if mode=='warm' else 8)
    with (out/f'rank{rank}.json').open('x') as f:json.dump(dict(rows=rows,batches=batches),f)


def parent(smoke_dir,out,smoke):
    root=Path(tempfile.mkdtemp(prefix='sr54-reset-'));print('artifacts',root,flush=True);smoke.fixture(root/'data')
    for mode in ('warm','cold'):
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        ps=[]
        for rank in range(2):
            env=dict(os.environ,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            cmd=['taskset','-c',str(sorted(os.sched_getaffinity(0))[rank]),sys.executable,'-IB',__file__,str(smoke_dir),str(root),mode,str(rank)]
            with (root/f'{mode}-{rank}.log').open('x') as f:ps.append(subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT))
        for p in ps:assert p.wait(timeout=450)==0,root
    def read(mode,rank):return json.loads((root/mode/f'rank{rank}.json').read_text())
    ranks=[]
    for rank in range(2):
        w,c=read('warm',rank),read('cold',rank);assert w['rows'][4:]==c['rows'] and w['batches'][4:]==c['batches'] and w['batches'][:4]==c['batches'][:4];ranks.append(c)
    assert ranks[0]['rows']==ranks[1]['rows'] and ranks[0]['batches']!=ranks[1]['batches']
    def logs(mode):return [tuple(r[k] for k in ('step','arm','loss','lr_factor')) for r in map(json.loads,(root/mode/'train_log.jsonl').read_text().splitlines())]
    assert logs('warm')==logs('cold') and len(logs('warm'))==8
    def ck(mode):return hashlib.sha256((root/mode/'model.pt').read_bytes()).hexdigest()
    assert ck('warm')==ck('cold')
    with out.open('x') as f:json.dump(dict(scope='synthetic two-rank CPU eager/Gloo',rank_zero_logs=logs('warm'),replica_states=ranks[0]['rows'],rank_batches=[r['batches'] for r in ranks],checkpoint_sha256=ck('warm')),f,indent=1)
    print('PASS: warmup replay, eight measured losses, both replica states and cold checkpoint',flush=True)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions required')
    smoke_dir=Path(sys.argv[1]).resolve();sys.path.insert(0,str(smoke_dir));import smoke_test as smoke
    if len(sys.argv)==5:worker(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),smoke)
    else:parent(smoke_dir,Path(sys.argv[2]),smoke)
