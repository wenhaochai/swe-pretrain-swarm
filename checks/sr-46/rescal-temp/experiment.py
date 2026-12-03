"""Offline calibration experiment. Run with taskset and timeout (see README)."""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time

START = time.monotonic()
OUT = Path(__file__).resolve().parent
assert sys.flags.isolated and sys.dont_write_bytecode and not sys.flags.optimize
cpu, = os.sched_getaffinity(0)
assert cpu not in (25, 29)
BASE = Path('/workspace/residual-calibration46')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(BASE/'experiment.py') == 'd1947abcb2f8e0d9afd021199b1c78c9906d841d8cfc75d7f651bbe6b5dcbf8c'
assert sha(BASE/'results.json') == 'd60a38189c388091e82daf20f734db7d04d75e1476660b305c506413748d6538'
ref = json.loads((BASE/'results.json').read_text())
r = runpy.run_path(str(BASE/'experiment.py'))
torch, np, F, d, c, V = (r[k] for k in ('torch', 'np', 'F', 'd', 'c', 'V'))
LO, HI, STEPS = 1/16, 8., 32


def calibrate(model, data):
    x,y,arg = data
    rows = [model(xx)[aa] for xx,aa in zip(x.split(8), arg.split(8))]
    z = torch.cat(rows).double()
    truth = z.gather(1,y[arg].unsqueeze(1)).sum().item()
    # Derivative of pooled summed NLL wrt inverse temperature.
    def grad(b):
        return ((b*z).softmax(-1)*z).sum().item()-truth
    l,h = LO,HI
    if grad(l)>=0: beta=l
    elif grad(h)<=0: beta=h
    else:
        for _ in range(STEPS):
            mid=(l+h)/2
            if grad(mid)>0: h=mid
            else: l=mid
        beta=(l+h)/2
    obs = torch.bincount(y[arg],minlength=V)
    def residual(b):
        exp=torch.zeros(V,dtype=torch.float64)
        for zz in rows:
            exp+=(zz*b).double().softmax(-1).sum(0)
        assert abs(exp.sum().item()-len(z))<1e-8
        return (.5*((obs.double()+1)/(exp+1)).log()).float()
    fit_nll=lambda b: (torch.logsumexp(z*b,1).sum().item()-b*truth)/len(z)
    assert fit_nll(beta)<=fit_nll(1)+1e-12
    return {'raw':(1.,0.), 'temp':(beta,0.), 'residual':(1.,residual(1.)),
            'temp_refit_residual':(beta,residual(beta))}, dict(beta=beta,temperature=1/beta,
            fit_arg_nats_raw=fit_nll(1.),fit_arg_nats_temp=fit_nll(beta),fit_mean_derivative=grad(beta)/len(z))


def score(model, arms, data, ci, repodens, baseline):
    x,y,arg = data
    groups=dict(ci['counts'],**repodens)
    sums={k:{a:np.zeros(3) for a in arms} for k in groups}
    repo_ids=torch.arange(len(repodens)).repeat_interleave(torch.tensor([v['windows'] for v in repodens.values()]))
    for xx,yy,aa,rr in zip(x.split(8),y.split(8),arg.split(8),repo_ids.split(8)):
        raw=model(xx); valid=yy!=-100; pos=aa.any(1)[:,None]
        sels=dict(total=valid,arg_present=valid&pos,arg_absent=valid&~pos)
        sels.update({k: valid&(rr==i)[:,None] for i,k in enumerate(repodens) if (rr==i).any()})
        for arm,(b,bias) in arms.items():
            # All scored and unscored positions receive the same transform.
            loss=F.cross_entropy((raw*b+bias).transpose(1,2),yy,reduction='none').double()/math.log(2)
            for key,sel in sels.items():
                sums[key][arm]+=np.array([float(loss[sel&aa].sum()),float(loss[sel&~aa].sum()),float(loss[sel].sum())])
    scores={}
    for key,den in groups.items():
        scores[key]={}
        for arm,(a,n,t) in sums[key].items():
            assert abs(a+n-t)<1e-7
            scores[key][arm]=dict(arg_bits=a,nonarg_bits=n,all_bits=t,nonarg_bits_per_token=n/den['nonarg_tokens'],
                arg_bits_per_literal_byte=a/den['arg_bytes'] if den['arg_bytes'] else None)
            if key in ci['counts'] and arm in ('raw','residual'):
                assert scores[key][arm]==baseline['scores'][key][arm], (key,arm,scores[key][arm],baseline['scores'][key][arm])
    for arm in arms:
        assert max(abs(sums['total'][arm]-sum(sums[k][arm] for k in repodens)))<1e-7
    return scores


@torch.inference_mode()
def main():
    assert not (OUT/'results.json').exists()
    fit,ev=d['reconstruct'](); indices=ref['check_indices']; check=[ev[i] for i in indices]
    assert indices==r['old']['split_row_index']['test'] and len(set(k for k,_,_ in check))==len(check)==6
    assert not ({k for k,_,_ in fit}&{k for k,_,_ in check}) and not ({h for _,h,_ in fit}&{h for _,h,_ in check})
    vocab=c['vocabulary'](fit)
    assert r['sha'](b''.join(bytes([len(p)])+p for p in vocab))==r['old']['verified']['vocab_sha256']
    fd,fi,_=r['panel'](fit,vocab,'fit'); assert fi==ref['fit']; del fit
    models={}; arms={}; results={}
    for key in r['MODELS']:
        models[key]=d['load'](key,V); arms[key],fitinfo=calibrate(models[key],fd)
        results[key]=dict(fit=fitinfo,checkpoint_sha256=d['CHECKPOINTS'][key])
    cd,ci,_=r['panel'](check,vocab,'check'); assert ci==ref['check']
    repodens={}; off=0
    for idx,row in zip(indices,check):
        rd,ri,_=r['panel']([row],vocab,'check'); den=ri['counts']['total']; w=den['windows']
        assert all(torch.equal(t,s[off:off+w]) for t,s in zip(rd,cd)); off+=w
        repodens[f'repo_{idx}']=den
    assert off==len(cd[0]) and all(sum(v[k] for v in repodens.values())==n for k,n in ci['counts']['total'].items())
    for key in models:
        results[key]['scores']=score(models[key],arms[key],cd,ci,repodens,ref['models'][key]); results[key]['exact_replay']=True
    report=dict(fit=fi,check=ci,repos=repodens,models=results,inverse_temperature_bounds=[LO,HI],bisections=STEPS,
        experiment_sha256=sha(Path(__file__)),reference_sha256=sha(BASE/'results.json'),cpu=cpu,torch=torch.__version__,numpy=np.__version__,seconds=time.monotonic()-START)
    with (OUT/'results.json').open('x') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')

if __name__=='__main__': main()
