"""Run one extra real update to close the mixed and control CPU cycles."""
import argparse,json,os,socket,subprocess,sys,tempfile
from pathlib import Path
import torch
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));from clock_cadence import cadence
from read_timing_tail import readout

parser=argparse.ArgumentParser();parser.add_argument('--cycles',type=int,default=1);parser.add_argument('--seed',type=int,default=5346);parser.add_argument('--control-first',action='store_true');parser.add_argument('--context',type=int,choices=(32,258),default=32);args=parser.parse_args()
assert args.cycles>=1;steps=3+16*args.cycles
torch.set_num_threads(1);env=dict(os.environ,GLOO_SOCKET_IFNAME='lo',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
with tempfile.TemporaryDirectory(prefix='closed-cycle-') as tmp:
    root=Path(tmp)
    for name in ('train.py','model.py','optim.py','indexed_ce.py','paired_ce.py'):
        source=subprocess.check_output(['git','-C',str(src),'show','d5ae274:sr-53/inkling-ce-pilot/'+name])
        if name=='train.py':
            assert source.count(b'step>=18 if a.cpu_smoke')==1;source=source.replace(b'step>=18 if a.cpu_smoke',f'step>={steps} if a.cpu_smoke'.encode())
            assert source.count(b'T=32 if a.cpu_smoke')==1;source=source.replace(b'T=32 if a.cpu_smoke',f'T={args.context} if a.cpu_smoke'.encode())
        (root/name).write_bytes(source)
    results=[]
    for arm in (('control','mixed') if args.control_first else ('mixed','control')):
        with socket.socket() as s:s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        cmd=[sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(root/'train.py'),'--cpu-smoke','--data','/data','--out',str(root/arm),'--seed',str(args.seed)]
        subprocess.run(cmd+(['--reference-only'] if arm=='control' else []),env=env,check=True)
        p=root/arm;rows=json.loads((p/'ce_timing.json').read_text())['steps'];assert len(rows)==steps
        cycles=cadence(rows,map(json.loads,(p/'clock.jsonl').read_text().splitlines()));assert [v['start'] for v in cycles]==list(range(2,steps-1,16))
        slots=[v['by_arm_cadence_s'] for v in cycles];elapsed={k:sum(v[k] for v in slots) for k in ('reference','indexed')};reported=readout(map(json.dumps,rows))['elapsed_steps_per_second'];print(json.dumps(dict(arm=arm,cycle_slots=slots,start_to_start_s=elapsed,indexed_over_reference_cadence=elapsed['reference']/elapsed['indexed'],indexed_over_reference_reported=reported['indexed']/reported['reference'])),flush=True)
        results.append(([r['loss'] for r in rows],torch.load(p/'model.pt',map_location='cpu',weights_only=True)))
    (a,x),(b,y)=results;assert a==b and x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x);print('rank-0 losses and final checkpoint tensors exact',len(a),len(x))
