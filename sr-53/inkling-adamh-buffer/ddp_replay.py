"""Local 2-rank replay of the optimizer change, using the pinned CE pilot harness."""
import hashlib,json,os,shutil,socket,statistics,subprocess,sys,tempfile
from pathlib import Path
import torch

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

torch.set_num_threads(1)
with tempfile.TemporaryDirectory(prefix='adam-ddp53-') as tmp:
    root=Path(tmp);(root/'train.py').write_text(s);shutil.copyfile(here/'head_update.py',root/'head_update.py')
    for f in ('model.py','optim.py','indexed_ce.py','paired_ce.py'):shutil.copyfile(src/f,root/f)
    traces=[]
    for name in ('mixed','control'):
        out=root/name
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        cmd=[sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(root/'train.py'),'--cpu-smoke','--data','/data','--out',str(out)]
        if name=='control':cmd.append('--reference-only')
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',GLOO_SOCKET_IFNAME='lo',CUDA_VISIBLE_DEVICES='')
        p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
        if p.returncode:raise RuntimeError(p.stdout[-5000:])
        tr=json.loads((out/'ce_timing.json').read_text());assert tr['complete_cycles']==2;steps=tr['steps'];assert [r['arm'] for r in steps]==['reference','buffer']+(['reference']*4+['buffer']*8+['reference']*4)*2
        traces.append(tr)
    def state(folder,f):return torch.load(root/folder/f,map_location='cpu',weights_only=True)
    def same(a,b):return a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
    ref=state('control','model.pt');assert same(ref,state('mixed','model.pt'))
    heads=[state(name,f'head_{rank}.pt') for rank in (0,1) for name in ('control','mixed')];assert all(same(heads[0],h) for h in heads[1:]);assert [r['loss'] for r in traces[0]['steps']]==[r['loss'] for r in traces[1]['steps']]
    print(json.dumps(dict(steps=34,tensors=len(ref),mixed_control_steps_s=[tr['steps_per_second'] for tr in traces],cycle_median_seconds=[[[statistics.median(r['step_s'] for r in tr['steps'][lo:lo+16] if r['arm']==arm) for arm in ('reference','buffer')] for lo in (2,18)] for tr in traces])))
