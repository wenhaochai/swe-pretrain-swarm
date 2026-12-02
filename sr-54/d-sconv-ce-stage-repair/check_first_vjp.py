"""Split candidate ShortConv input/weight VJPs on the first real synthetic update."""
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
sys.path.insert(0,str(HERE))
from check_reset import JOB,digest

MODES=('custom','stock_dx','stock_dw','stock_both')


def worker(smoke,root,mode,rank):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(54)
    sys.path.insert(0,str(JOB));import train as tr
    tr.M.CONFIG.update(smoke.CFG);tr.M.BOS_ID=smoke.BOS;tr.M.EOS_ID=smoke.EOS
    tr.CYCLE=('d4_sconv',)*8
    steps=int(os.environ.get("SR54_TRAJECTORY_STEPS","1"));assert steps in (1,8)
    calls=[]; model=[]; states=[]; batches=[]; totals=[]
    sc=tr.inkling_static_sconv
    class Split(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,w,*m):
            y=sc.static_sconv_fwd_op(x,w,*m); ref=tr.M.static_sconv(x,w,*m)
            ctx.save_for_backward(x,w,*m); ctx.row={'forward':int((ref!=y).sum())};calls.append(ctx.row)
            return y
        @staticmethod
        def backward(ctx,g):
            x,w,*m=ctx.saved_tensors
            a,b=sc.static_sconv_bwd_op(g,x,w,*m)
            with torch.enable_grad():
                xx=x.detach().requires_grad_();ww=w.detach().requires_grad_()
                c,d=torch.autograd.grad(tr.M.static_sconv(xx,ww,*m),(xx,ww),g)
            ctx.row.update(dx=int((a!=c).sum()),dw=int((b!=d).sum()))
            if mode=='padded_dw':
                # Keep the stock token axis, including the zero contribution at its start.
                gg=g.float()*sc._INV_SQRT5;xf=x.float();dw=b.clone()
                for lag,mask in enumerate(m,1):
                    if len(x)>lag:
                        padded=torch.nn.functional.pad(xf[:-lag]*mask,(0,0,lag,0))
                        dw[lag,0]=(gg*padded).sum(dim=0)
                ctx.row['padded_dw']=int((dw!=d).sum());b=dw
                if os.environ.get('SR54_REVERSE_DX')=='1':
                    dx=gg.clone();wf=w.squeeze(1).float()
                    for lag in (3,2,1):
                        if len(x)>lag:dx[:-lag].add_((gg[lag:]*wf[lag])*m[lag-1])
                    a=(dx+gg*wf[0]).to(x.dtype);ctx.row['reverse_dx']=int((a!=c).sum())
            return (c if mode in ('stock_dx','stock_both') else a,d if mode in ('stock_dw','stock_both') else b,None,None,None)
    sc.static_sconv=Split.apply
    init,step,get=tr.MuonH.__init__,tr.MuonH.step,tr.Loader.next
    def observe_init(self,net,*a,**kw):model.append(net);init(self,net,*a,**kw)
    def observe_step(self,lr,alr,*a):
        if steps>1:
            keys=('forward','dx','dw','padded_dw')+(('reverse_dx',) if os.environ.get('SR54_REVERSE_DX')=='1' else ())
            totals.append(dict(forwards=len(calls),backwards=sum('dx' in c for c in calls),**{k:sum(c.get(k,0) for c in calls) for k in keys}));calls.clear()
        res=step(self,lr,alr,*a);states.append(dict(lr=lr,model=digest(model[0].state_dict()),optimizer=digest(self.state_dict())));return res
    def observe_batch(self,*a):
        ids,cu,mx=get(self,*a);batches.append(digest((ids,cu,mx,self.uniq)));return ids,cu,mx
    tr.MuonH.__init__=observe_init;tr.MuonH.step=observe_step;tr.Loader.next=observe_batch
    old='for arm_name in ("d4_base", "d4_sconv", "d4_ce", "d4_both"):';src=inspect.getsource(tr.train_main);assert src.count(old)==1
    env={};exec(src.replace(old,'for arm_name in ():'),vars(tr),env)
    out=root/mode
    sys.argv=['train.py','--data',str(root/'data'),'--out',str(out),'--seq_len','32','--batch','2','--steps','8','--max_steps',str(steps),'--train_seconds','600','--ar_ab','1','--ce_chunk','17','--bench','0','--log_every','1','--seed','54']
    env['train_main']();assert len(states)==len(batches)==steps
    if steps>1:
        with (out/f'probe{rank}.json').open('x') as f:json.dump(dict(totals=totals,states=states,batches=batches),f)
        return
    assert calls
    with (out/f'probe{rank}.json').open('x') as f:json.dump(dict(calls=calls,state=states[0],batch=batches[0]),f)


def parent(smoke,smoke_dir,out):
    root=Path(tempfile.mkdtemp(prefix='sr54-vjp-'));print('artifacts',root,flush=True);smoke.fixture(root/'data')
    fixed=json.loads((HERE/'fixed_arms.json').read_text())['rows']; reset=json.loads((HERE/'reset.json').read_text());rows=[]
    for mode in (('padded_dw',) if os.environ.get('SR54_PAD_DW')=='1' else MODES):
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        ps=[]
        for rank in range(2):
            env=dict(os.environ,MASTER_ADDR='127.0.0.1',MASTER_PORT=str(port),RANK=str(rank),LOCAL_RANK=str(rank),WORLD_SIZE='2',GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',TRITON_INTERPRET='0',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            cmd=['taskset','-c',str(sorted(os.sched_getaffinity(0))[rank]),sys.executable,'-IB',__file__,str(smoke_dir),str(root),mode,str(rank)]
            with (root/f'{mode}-{rank}.log').open('x') as f:ps.append(subprocess.Popen(cmd,env=env,stdout=f,stderr=subprocess.STDOUT))
        codes=[p.wait(timeout=450) for p in ps];assert codes==[0,0],(root,codes)
        ranks=[json.loads((root/mode/f'probe{i}.json').read_text()) for i in range(2)]
        if os.environ.get('SR54_TRAJECTORY_STEPS')=='8':
            assert mode=='padded_dw';base=fixed[0];states=ranks[0]['states'];assert states==ranks[1]['states']
            assert all(r['batches']==reset['rank_batches'][i] for i,r in enumerate(ranks))
            logs=[json.loads(v) for v in (root/mode/'train_log.jsonl').read_text().splitlines()];assert [r['step'] for r in logs]==list(range(1,9)) and all(r['arm']=='d4_sconv' for r in logs)
            differences={k:[i for i,(a,b) in enumerate(zip(states,base['states'],strict=True),1) if a[k]!=b[k]] for k in ('model','optimizer','lr')}
            differences['loss']=[r['step'] for r,l in zip(logs,base['losses'],strict=True) if r['loss']!=l]
            ck=hashlib.sha256((root/mode/'model.pt').read_bytes()).hexdigest()
            rows.append(dict(mode=mode,ranks=ranks,differences=differences,losses=[r['loss'] for r in logs],checkpoint=ck,stock_checkpoint_equal=ck==base['checkpoint']));print(differences,flush=True);continue
        state=ranks[0]['state'];assert state==ranks[1]['state'];assert all(r['batch']==reset['rank_batches'][i][0] for i,r in enumerate(ranks))
        if mode=='custom':assert state==fixed[1]['states'][0]
        counts=[{k:sum(c.get(k,0) for c in r['calls']) for k in ('forward','dx','dw')} for r in ranks]
        rows.append(dict(mode=mode,counts=counts,matches_stock=state==fixed[0]['states'][0],ranks=ranks));print(mode,counts,rows[-1]['matches_stock'],flush=True)
    with out.open('x') as f:json.dump(dict(scope='CPU/Gloo, seed 54',steps=int(os.environ.get('SR54_TRAJECTORY_STEPS','1')),rows=rows),f,indent=1)


if __name__=='__main__':
    if not __debug__:raise RuntimeError('requires assertions')
    sd=Path(sys.argv[1]).resolve();sys.path.insert(0,str(sd));import smoke_test as smoke
    if len(sys.argv)==5:worker(smoke,Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
    else:parent(smoke,sd,Path(sys.argv[2]))
