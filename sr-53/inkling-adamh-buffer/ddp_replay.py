"""Local 2-rank replay of the optimizer change, using the pinned CE pilot harness."""
import json,os,shutil,socket,statistics,subprocess,sys,tempfile
from pathlib import Path
import torch

cross=len(sys.argv)>2 and sys.argv[2]=='--cross'
src=Path(sys.argv[1]); here=Path(__file__).resolve().parent
s=(src/'train.py').read_text()
def sub(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
sub('from optim import MuonH','import optim\nfrom optim import MuonH\nfrom head_update import adamh')
s=s.replace("'indexed'","'buffer'")
sub("wrap.fn=fs[int(arm=='buffer' and not a.reference_only)];wrap.check=fs[1] if step==0 else None","wrap.fn=fs[0];wrap.check=None\n        optim._adamh_c=adamh if arm=='buffer' and not a.reference_only else optim._adamh")
sub('step>=18 if a.cpu_smoke','step>=34 if a.cpu_smoke')
sub('    if rank==0:\n        torch.save',"    torch.save(dict(head=wrap.net.lm_head.weight.detach(),mu=opt.h_mu,nu=opt.h_nu),a.out/f'head_{rank}.pt')\n    if rank==0:\n        torch.save")

if cross:
    sub('T=32 if a.cpu_smoke','T=128 if a.cpu_smoke')
    sub('        wrap.fn=fs[0]',"        if os.environ.get('REVERSE_LABELS')=='1':arm='buffer' if arm=='reference' else 'reference'\n        wrap.fn=fs[0]")
torch.set_num_threads(1)
with tempfile.TemporaryDirectory(prefix='adam-ddp53-') as tmp:
    root=Path(tmp);(root/'train.py').write_text(s);shutil.copyfile(here/'head_update.py',root/'head_update.py')
    for f in ('model.py','optim.py','indexed_ce.py','paired_ce.py'):shutil.copyfile(src/f,root/f)
    traces=[]
    names=('mixed','control','reverse') if cross else ('mixed','control')
    for name in names:
        out=root/name
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        cmd=[sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(root/'train.py'),'--cpu-smoke','--data','/data','--out',str(out)]
        if cross:cmd.extend(['--seed','7'])
        if name=='control':cmd.append('--reference-only')
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='',REVERSE_LABELS=str(int(name=='reverse')))
        p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
        if p.returncode:raise RuntimeError(p.stdout[-5000:])
        tr=json.loads((out/'ce_timing.json').read_text());assert tr['complete_cycles']==2;steps=tr['steps'];labels=['reference','buffer']+(['reference']*4+['buffer']*8+['reference']*4)*2;assert [r['arm'] for r in steps]==(['reference' if x=='buffer' else 'buffer' for x in labels] if name=='reverse' else labels)
        traces.append(tr)
    def state(folder,f):return torch.load(root/folder/f,map_location='cpu',weights_only=True)
    def same(a,b):return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    ref=state('control','model.pt');assert all(same(ref,state(name,'model.pt')) for name in names)
    heads=[state(name,f'head_{rank}.pt') for rank in (0,1) for name in names];assert all(same(heads[0],h) for h in heads[1:]);assert all([r['loss'] for r in tr['steps']]==[r['loss'] for r in traces[0]['steps']] for tr in traces)
    print(json.dumps(dict(steps=34,tensors=len(ref),mixed_control_steps_s=[tr['steps_per_second'] for tr in traces],cycle_median_seconds=[[[statistics.median(r['step_s'] for r in tr['steps'][lo:lo+16] if r['arm']==arm) for arm in ('reference','buffer')] for lo in (2,18)] for tr in traces])))
    if cross:
        ratios=[]
        for a,b in zip(traces[0]['steps'][2:],traces[2]['steps'][2:]):
            assert a['step']==b['step'] and a['arm']!=b['arm']
            t={r['arm']:r['step_s'] for r in (a,b)}; ratios.append(t['reference']/t['buffer'])
        print(json.dumps(dict(same_step_reference_over_buffer=statistics.median(ratios),cycle_medians=[statistics.median(ratios[:16]),statistics.median(ratios[16:])],buffer_wins=sum(r>1 for r in ratios),pairs=len(ratios))))
