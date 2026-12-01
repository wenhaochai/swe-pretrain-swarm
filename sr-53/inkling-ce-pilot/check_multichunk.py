"""Exercise the pilot's CE chunk boundary on real train tokens without editing its archive."""
import json,os,shutil,socket,statistics,subprocess,sys,tempfile
from pathlib import Path

src=Path(__file__).resolve().parent
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='')
with tempfile.TemporaryDirectory(prefix='ce-multichunk-') as tmp:
    root=Path(tmp);s=(src/'train.py').read_text();assert s.count('T=32 if a.cpu_smoke')==1
    anchor='        wrap.fn=fs[';assert s.count(anchor)==1
    s=s.replace(anchor,"        if step>=2 and os.environ.get('CE_REVERSED')=='1':arm='indexed' if arm=='reference' else 'reference'\n"+anchor)
    (root/'train.py').write_text(s.replace('T=32 if a.cpu_smoke','T=258 if a.cpu_smoke'))
    for name in ('model.py','optim.py','indexed_ce.py','paired_ce.py'):shutil.copyfile(src/name,root/name)
    for arm in ('mixed','control','reverse'):
        env['CE_REVERSED']=str(int(arm=='reverse'))
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        cmd=[sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(root/'train.py'),'--cpu-smoke','--data','/data','--out',str(root/arm),'--seed','11']
        if arm=='control':cmd.append('--reference-only')
        subprocess.run(cmd,env=env,check=True,timeout=360)
    subprocess.run([sys.executable,'-I','-B',str(src/'check_replay.py'),str(root/'mixed'),str(root/'control')],env=env,check=True)
    import torch
    torch.set_num_threads(1)
    def trace(arm):return json.loads((root/arm/'ce_timing.json').read_text())
    a,b=trace('mixed'),trace('reverse');assert a['complete_cycles']==b['complete_cycles']==1
    assert [r['loss'] for r in a['steps']]==[r['loss'] for r in b['steps']]
    x,y=[torch.load(root/arm/'model.pt',map_location='cpu',weights_only=True) for arm in ('mixed','reverse')]
    assert x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x)
    ratios=[]
    for p,q in zip(a['steps'][2:],b['steps'][2:]):
        assert p['step']==q['step'] and p['arm']!=q['arm'];t={r['arm']:r['step_s'] for r in (p,q)};ratios.append(t['reference']/t['indexed'])
    print(json.dumps(dict(reverse=b['steps_per_second'],paired_reference_over_indexed=statistics.median(ratios),indexed_faster=sum(r>1 for r in ratios),pairs=len(ratios))))
