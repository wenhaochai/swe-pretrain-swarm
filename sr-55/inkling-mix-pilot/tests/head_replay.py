"""python -I -B tests/head_replay.py /path/to/pinned/head_update.py; no GPU payload changes."""
import hashlib,json,os,shutil,socket,subprocess,sys,tempfile
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from readout import readout
src=Path(__file__).resolve().parents[1];peer=Path(sys.argv[1]);torch.set_num_threads(1)
assert hashlib.sha256(peer.read_bytes()).hexdigest()=='d6c32bb91f162d26777115e702a16b4b492b0a937602840d04af087e1be7fe19'
assert sys.argv[2:] in ([],['--reverse-replication'])
reverse=bool(sys.argv[2:]);steps=34 if reverse else 18;seed=71 if reverse else 55
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)

def digest(p):
    h=hashlib.sha256();state=torch.load(p,map_location='cpu',weights_only=True)
    for k,t in sorted(state.items()):h.update(k.encode());h.update(t.contiguous().view(torch.uint8).numpy())
    return len(state),h.hexdigest()

with tempfile.TemporaryDirectory(prefix='sr55-head-replay-') as tmp:
    results={}
    for variant in (('reference_only','mixed') if reverse else ('mixed','reference_only')):
        run=Path(tmp)/variant;run.mkdir();out=run/'out'
        for f in ['model.py','optim.py','ordered_mix.py']:shutil.copy(src/f,run/f)
        shutil.copy(peer,run/'head_update.py')
        s=replace((src/'train.py').read_text(),'step>=4 if a.cpu_smoke',f'step>={steps} if a.cpu_smoke')
        s=replace(s,'from optim import MuonH','import optim\nfrom head_update import adamh\nfrom optim import MuonH')
        s=replace(s,"M.message_attn_res_all=reference if arm=='reference' else ordered", ("optim._adamh_c=adamh if arm=='reference' else optim._adamh" if reverse else "optim._adamh_c=optim._adamh if arm=='reference' else adamh") if variant=='mixed' else 'optim._adamh_c=optim._adamh')
        s=replace(s,"torch.save(wrap.net.state_dict(),a.out/'model.pt')","torch.save(dict(mu=opt.h_mu,nu=opt.h_nu),a.out/'moments.pt');torch.save(wrap.net.state_dict(),a.out/'model.pt')")
        (run/'train.py').write_text(s)
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
        cmd=[sys.executable,'-I','-B','-m','torch.distributed.run','--rdzv-backend=static','--master-addr=127.0.0.1',f'--master-port={port}','--nproc-per-node=2',str(run/'train.py'),'--cpu-smoke','--data','/data','--out',str(out),'--seed',str(seed)]
        env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',GLOO_SOCKET_IFNAME='lo',NANOTB_ROOT='/task')
        p=subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
        if p.returncode:raise RuntimeError(p.stdout[-5000:])
        tr=json.loads((out/'mix_timing.json').read_text());timing=readout(tr);assert timing['complete_cycles']==(steps-2)//16 and len(tr['steps'])==steps
        timing['buffer_over_reference_by_cycle']=[1/v if reverse else v for v in timing['cycle_speed_ratios']]
        results[variant]=dict(weights=digest(out/'model.pt'),moments=digest(out/'moments.pt'),losses=[r['loss'] for r in tr['steps']],timing=timing)
    a,b=results['mixed'],results['reference_only']
    for k in ('weights','moments','losses'):assert a[k]==b[k],k
    print(json.dumps(dict(weights=a['weights'],moments=a['moments'],losses=a['losses'],mixed=a['timing'],control=b['timing'],seed=seed,ordered_label=('reference in both' if reverse else 'buffer in mixed; reference in control'))))
