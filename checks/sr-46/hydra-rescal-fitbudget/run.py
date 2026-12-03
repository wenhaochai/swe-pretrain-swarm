"""Fresh S2 scratch training; change only the step-256 readout budget."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
AGE = Path('/workspace/hydra-rescal-age46')
SEEDS = {46211:25, 46212:29}
SHUFFLE = 20261202
PINS = {'run.py':'01cc94adccde0022915b9c38de9eb5c71c4b437fb934e3a0b12c9c0cc0f2bac3',
        'seed46211.json':'5c965fbbb753e1307353b50adefe87d8f4c2c3752b1cd61725c63cb6242168ff',
        'seed46212.json':'e85358a3293197ad3069eb07adec488f82a73176314c634ad2e81e38abda2c08'}

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()

def worker(out, seed):
    cpu = SEEDS[seed]
    os.sched_setaffinity(0, {cpu})
    src = (AGE/'run.py').read_text()
    marker = "    if step not in r['checkpoints']:continue"
    assert src.count(marker) == 1
    # Execute the unchanged initialization and every optimizer update, omitting
    # inference-only intermediate readouts. Parent setup writes only scratch metadata.
    sys.argv = [__file__, str(out.with_suffix('.setup')), str(seed)]
    g = {'__file__':__file__}
    exec(compile(src.split(marker)[0], str(AGE/'run.py'), 'exec'), g)
    assert g['step'] == 256 and os.sched_getaffinity(0) == {cpu}
    np,torch,F,m,logits,cal,x,y,w,V,eos = [g[k] for k in ('np','torch','F','m','logits','cal','x','y','weight','V','eos')]
    old = json.loads((AGE/f'seed{seed}.json').read_text())
    digest = lambda a: hashlib.sha256(a.astype('<i8').tobytes()).hexdigest()
    assert digest(cal) == old['cal_sha256']
    order = np.random.default_rng(SHUFFLE).permutation(cal)
    a = dict(seed=seed,cpu=cpu,steps=256,train_positions=256*2*160,fit_windows=len(x),order_sha256=digest(order),budgets={},losses={},arg_bytes=[],arg_targets=[],other_targets=[])
    biases = {'raw':0.}
    m.eval()
    with torch.inference_mode():
        for n in (8,32,128):
            idx = np.sort(order[:n])  # sort only AFTER selection for canonical pairwise replay
            mask = w[idx] == 1
            obs = torch.bincount(y[idx][mask],minlength=V).double()
            e = torch.zeros_like(obs)
            for ii in torch.from_numpy(idx).split(2):
                e += logits(m,x[ii])[w[ii]==1].double().softmax(-1).sum(0)
            assert abs(float(e.sum()-obs.sum())) < 1e-8
            biases[str(n)] = (.5*((obs+1)/(e+1)).log()).float()
            a['budgets'][str(n)] = dict(windows=n,set_sha256=digest(idx),arg_targets=int(mask.sum()),lex_targets=int((w[idx]>0).sum()),prefix_positions=n*160,last_arg_prefix_positions=int((mask*torch.arange(1,161)).amax(dim=1).sum()),optimizer_overlap=int(np.isin(idx,g['schedule']).sum()))
        for name in biases: a['losses'][name] = dict(arg_bits=[],other_bits=[])
        for seq,mask,nb in g['ordered']:
            xi=torch.from_numpy(seq)[None]; target=xi[:,1:]; am=torch.from_numpy(mask[1:]); om=(~am)&(target[0]!=eos)
            a['arg_bytes'].append(nb); a['arg_targets'].append(int(am.sum())); a['other_targets'].append(int(om.sum()))
            z=logits(m,xi[:,:-1])
            for name,b in biases.items():
                bits=F.cross_entropy((z+b).transpose(1,2),target,reduction='none')[0].double()/g['math'].log(2)
                for bucket,sel in [('arg_bits',am),('other_bits',om)]: a['losses'][name][bucket].append(float(bits[sel].sum()))
    assert not g['s']._DEV_EVENTS
    for name,ref in [('raw','raw'),('128','refit')]: assert a['losses'][name]==old['runs']['256'][ref]
    out.write_text(json.dumps(a,allow_nan=False))

def main():
    assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
    assert PINS == {f:sha(AGE/f) for f in PINS}
    if sys.argv[1:2]==['--worker']: return worker(Path(sys.argv[2]),int(sys.argv[3]))
    assert len(sys.argv)<=2
    out=Path(sys.argv[1]) if len(sys.argv)==2 else ROOT/'aggregate.json'
    assert not out.exists()
    result=dict(age_sha256=PINS,source_sha256=sha(Path(__file__)),shuffle_seed=SHUFFLE,seeds={},worker_exit={})
    with tempfile.TemporaryDirectory() as tmp:
        jobs={}
        for seed in SEEDS:
            p=Path(tmp)/f'{seed}.json'
            jobs[seed]=(p,subprocess.Popen(['timeout','-k','10','720',sys.executable,'-IB',__file__,'--worker',str(p),str(seed)]))
        for seed,(p,job) in jobs.items():
            status=job.wait();result['worker_exit'][str(seed)]=status
            if status==0: result['seeds'][str(seed)]=json.loads(p.read_text())
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    if any(result['worker_exit'].values()): sys.exit('partial: see worker_exit')

if __name__=='__main__': main()
