"""Run matched dRel ABBA/BAAB/control; distinguish paired wall time from clock time."""
import json,math,os,socket,subprocess,sys,tempfile
from pathlib import Path
import torch
src=Path(__file__).resolve().parent;env=dict(os.environ,GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NANOTB_MODE='speedrun');env.pop('NANOTB_TRAIN_SECONDS',None);torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as td:
    losses=None;state=None
    for opts in ([],['--reverse'],['--all-parent']):
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        out=Path(td)/(''.join(opts) or 'forward');cmd=[sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(src/'train_drel.py'),'--cpu-smoke','--parent-model',sys.argv[1],'--data','/data','--out',str(out),'--seed','5380',*opts]
        p=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=240)
        if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-6000:])
        timing=json.loads((out/'drel_timing.json').read_text());rows=timing['steps'];assert timing['complete_cycles']==1 and len(rows)==18
        clock=[json.loads(s) for s in (out/'clock.jsonl').read_text().splitlines()];assert clock[0]['world_size']==2 and [r['step'] for r in clock[1:]]==list(range(1,19))
        for i,r in enumerate(rows):
            x=(i%2 if i<2 else int(6<=i<14))^('--reverse' in opts);slot=('zero','tail')[x];assert r['step']==i and r['slot']==slot and r['dkv_warps']==4 and r['route']==('zero' if '--all-parent' in opts else slot)
            assert math.isfinite(r['crop_step_s']) and r['crop_step_s']>=r['step_s']>0 and math.isfinite(r['loss'])
        totals={k:sum(r['step_s'] for r in rows[2:] if r['slot']==k) for k in ('zero','tail')};assert totals==timing['slot_seconds'];got=[r['loss'] for r in rows];sd=torch.load(out/'model.pt',weights_only=True)
        if state is not None:assert got==losses and state.keys()==sd.keys() and all(torch.equal(state[k],sd[k]) for k in state)
        else:losses,state=got,sd
        print(json.dumps(dict(opts=opts,slot_seconds=totals,slot_tail_over_zero=totals['tail']/totals['zero'])),flush=True)
    print('exact across three runs:',len(losses),'losses and',len(state),'saved tensors')
