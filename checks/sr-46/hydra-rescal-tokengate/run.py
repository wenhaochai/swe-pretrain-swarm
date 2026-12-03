"""Fresh pinned H2a S2 trajectories; compare frozen readouts at update 256."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
BASE = Path('/workspace/hydra-rescal-fitbudget46')
PINS = {'run.py':'59651efe28a94108b1900191ba6ff3da360d564b207092595b9e390ba1f2cf9b',
        'check.py':'12e1512ed8b371285abda0bdea077ebb9595a35d769129a0e0a21ee02f6bda55',
        'aggregate.json':'86ad2a1f26f2cab0f8a1421184ade58358579174b722cf8bdc83dca3e395e626'}
CPUS = {46211:25,46212:29}
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def correction(x, scale, residual):
    return scale[x].unsqueeze(-1) * residual


def probe(torch, x, eos, scale, residual):
    # Invoke the actual scoring map, not a second implementation. Check every
    # prefix of a small trace; vary both the future and the pre-EOS history.
    trace = torch.cat((x[0,1:8], x.new_tensor([eos]), x[1,1:12]))[None]
    f = lambda v: correction(v, scale, residual)
    orig = f(trace)
    for k in range(1, trace.shape[1]+1):
        assert torch.equal(f(trace[:,:k]), orig[:,:k])
        alt = trace.clone(); alt[:,k:] = eos
        assert torch.equal(f(alt)[:,:k], orig[:,:k])
    alt = trace.clone(); alt[:,:7] = eos
    assert torch.equal(f(alt)[:,7:], f(trace[:,7:])) and torch.equal(f(trace[:,7:]), orig[:,7:])
    f(alt.flip([1])); assert torch.equal(f(trace), orig)
    return dict(prefixes=trace.numel(), future_substitution=True, eos_suffix=True, stateless_repeat=True)


def stats(torch, values, unseen):
    v = values.double(); qs = torch.quantile(v, v.new_tensor([0.,.1,.5,.9,1.])).tolist()
    return dict(count=v.numel(), unseen=int(unseen.sum()), mean=float(v.mean()), quantiles=qs)


def worker(out, seed):
    base = runpy.run_path(str(BASE/'run.py'))
    assert all(sha(base['AGE']/k)==v for k,v in base['PINS'].items())
    # Reuse the pinned scratch trainer literally through the ordered fit selection.
    source = (BASE/'run.py').read_text().split('def worker(out, seed):\n',1)[1]
    marker = "    biases = {'raw':0.}"
    assert source.count(marker)==1
    import textwrap
    env = dict(base, out=out, seed=seed)
    exec(compile(textwrap.dedent(source.split(marker)[0]), str(BASE/'run.py'), 'exec'), env)
    g, a, order, digest = (env[k] for k in ('g','a','order','digest'))
    np,torch,F,m,logits,x,y,w,V,eos = (g[k] for k in ('np','torch','F','m','logits','x','y','weight','V','eos'))
    assert os.sched_getaffinity(0)=={CPUS[seed]} and torch.get_num_threads()==1
    prior = json.loads((BASE/'aggregate.json').read_bytes())['seeds'][str(seed)]
    assert prior['order_sha256']==digest(order)
    a.update(repos=sorted(g['val']), gates={}, probes={})
    fits = {}; m.eval()
    with torch.inference_mode():
        for budget in (32,128):
            k = str(budget); idx = np.sort(order[:budget]); xx=x[idx]; am=w[idx]==1; valid=w[idx]>0
            obs=torch.bincount(y[idx][am],minlength=V).double(); expected=torch.zeros_like(obs)
            for ii in torch.from_numpy(idx).split(2):
                expected += logits(m,x[ii])[w[ii]==1].double().softmax(-1).sum(0)
            assert abs(float(expected.sum()-obs.sum())) < 1e-8
            residual=(.5*((obs+1)/(expected+1)).log()).float()
            pos=torch.bincount(xx[am],minlength=V).double(); occ=torch.bincount(xx[valid],minlength=V).double()
            p=float(pos.sum()/occ.sum()); gate=(pos+16*p)/(occ+16); c=float(gate[xx[valid]].mean()); scale=(gate/c).float()
            assert (pos<=occ).all() and (gate[occ==0]==p).all() and abs(float(scale[xx[valid]].double().mean())-1)<1e-7
            fits[k]=(residual,scale,occ)
            b=dict(windows=budget,set_sha256=digest(idx),arg_targets=int(am.sum()),lex_targets=int(valid.sum()),prefix_positions=budget*160,last_arg_prefix_positions=int((am*torch.arange(1,161)).amax(dim=1).sum()),optimizer_overlap=int(np.isin(idx,g['schedule']).sum()))
            assert b==prior['budgets'][k]; a['budgets'][k]=b
            a['gates'][k]=dict(p=p,c=c,vocab=V,seen=int((occ>0).sum()),fit_valid=stats(torch,scale[xx[valid]],occ[xx[valid]]==0))
            a['probes'][k]=probe(torch,xx,eos,scale,residual)
        groups={k:{label:[] for label in ('check_arg','check_other')} for k in fits}
        for seq,mask,nb in g['ordered']:
            xi=torch.from_numpy(seq)[None]; pred=xi[:,:-1]; target=xi[:,1:]; z=logits(m,pred)
            # No bucket masks or next tokens enter the construction of any arm.
            offsets={'raw':0.}
            for k,(r,sc,occ) in fits.items(): offsets['full'+k]=r; offsets['gate'+k]=correction(pred,sc,r)
            am=torch.from_numpy(mask[1:]); om=(~am)&(target[0]!=eos)
            a['arg_bytes'].append(nb); a['arg_targets'].append(int(am.sum())); a['other_targets'].append(int(om.sum()))
            for arm,b in offsets.items():
                bits=F.cross_entropy((z+b).transpose(1,2),target,reduction='none')[0].double()/g['math'].log(2)
                row=a['losses'].setdefault(arm,dict(arg_bits=[],other_bits=[]))
                row['arg_bits'].append(float(bits[am].sum())); row['other_bits'].append(float(bits[om].sum()))
            for k in fits:
                for label,sel in [('check_arg',am),('check_other',om)]: groups[k][label].append(pred[0,sel])
        for k,group in groups.items():
            _,sc,occ=fits[k]
            for label,arrays in group.items():
                xx=torch.cat(arrays); a['gates'][k][label]=stats(torch,sc[xx],occ[xx]==0)
    assert not g['s']._DEV_EVENTS
    for arm,ref in [('raw','raw'),('full32','32'),('full128','128')]: assert a['losses'][arm]==prior['losses'][ref]
    out.write_text(json.dumps(a,allow_nan=False))


def main():
    assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
    assert {k:sha(BASE/k) for k in PINS}==PINS
    if sys.argv[1:2]==['--worker']: return worker(Path(sys.argv[2]),int(sys.argv[3]))
    assert len(sys.argv)<=2
    out=Path(sys.argv[1]) if len(sys.argv)==2 else ROOT/'aggregate.json'; assert not out.exists()
    subprocess.run(['timeout','60','taskset','-c','25',sys.executable,'-IB',str(BASE/'check.py')],stdout=subprocess.DEVNULL,check=True)
    report=dict(parent_sha256=PINS,source_sha256=sha(Path(__file__)),seeds={},worker_exit={})
    with tempfile.TemporaryDirectory() as tmp:
        jobs={}
        for seed,cpu in CPUS.items():
            path=Path(tmp)/f'{seed}.json'; jobs[seed]=(path,subprocess.Popen(['timeout','-k','10','720','taskset','-c',str(cpu),sys.executable,'-IB',__file__,'--worker',str(path),str(seed)]))
        for seed,(path,job) in jobs.items():
            status=job.wait(); report['worker_exit'][str(seed)]=status
            if status==0: report['seeds'][str(seed)]=json.loads(path.read_text())
    with out.open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    if any(report['worker_exit'].values()): sys.exit('partial: see worker_exit')

if __name__=='__main__': main()
