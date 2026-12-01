"""Two-rank CPU replay of mixed vs reference-only MuonH; not part of submission."""
import json,math,os,shutil,socket,statistics,subprocess,sys,tempfile
from pathlib import Path
import torch

src=Path(__file__).resolve().parents[1]
assert sys.flags.isolated

def replace_once(s,a,b):
    assert s.count(a)==1
    return s.replace(a,b)

with tempfile.TemporaryDirectory(prefix='sr55-mix-replay-') as t:
    root=Path(t); data=[]; states=[]; torch.set_num_threads(1)
    for variant in ('mixed','reference_only'):
        run=root/variant; run.mkdir(); out=run/'out'
        for name in ('model.py','ordered_mix.py','optim.py'): shutil.copy(src/name,run/name)
        s=replace_once((src/'train.py').read_text(),'step>=4 if a.cpu_smoke','step>=34 if a.cpu_smoke')
        if variant=='reference_only':
            s=replace_once(s,"M.message_attn_res_all=reference if arm=='reference' else ordered",'M.message_attn_res_all=reference')
        (run/'train.py').write_text(s)
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',NANOTB_ROOT='/task',GLOO_SOCKET_IFNAME='lo')
        with socket.socket() as sock:
            sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
        cmd=[sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(run/'train.py'),'--cpu-smoke','--data','/data','--out',str(out),'--seed','55']
        result=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
        if result.returncode: raise RuntimeError(result.stdout[-5000:])
        trace=json.loads((out/'mix_timing.json').read_text()); steps=trace['steps']; assert trace['complete_cycles']==2 and len(steps)==34
        expected=['reference','ordered']+(['reference']*4+['ordered']*8+['reference']*4)*2
        assert [r['arm'] for r in steps]==expected and all(r['step']==i and r['step_s']>0 and math.isfinite(r['loss']) for i,r in enumerate(steps))
        for arm in ('reference','ordered'):
            wall=[r['step_s'] for r in steps[2:] if r['arm']==arm];assert len(wall)==16
            assert trace['steps_per_second'][arm]==1/statistics.median(wall)
        states.append(torch.load(out/'model.pt',weights_only=True,map_location='cpu')); data.append(trace)
    a,b=states;assert a.keys()==b.keys(); assert all(torch.equal(a[k],b[k]) for k in a)
    losses=[[r['loss'] for r in tr['steps']] for tr in data]; assert losses[0]==losses[1]
    print(json.dumps(dict(world_size=2,updates=34,losses_exact=True,first_loss=losses[0][0],last_loss=losses[0][-1],final_tensors_exact=len(a),final_elements=sum(x.numel() for x in a.values()),complete_cycles=2,timed_steps_per_arm=16,mixed_steps_per_second=data[0]['steps_per_second'],control_same_operator_by_label=data[1]['steps_per_second'])))
