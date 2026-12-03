"""Verify per-repo replay, calibrator optimality against the grid and matched transfer contrasts."""
from pathlib import Path
import hashlib,json,math,sys
root=Path(__file__).resolve().parent; prior=Path('/workspace/hydra-copyweight-online46');h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); replay=0
assert not sys.flags.optimize
for seed in (46211,46212):
    r=json.loads((root/f'{seed}.json').read_bytes());p=prior/f'{seed}.json';ref=json.loads(p.read_bytes());assert r['source_sha256']==h(root/'run.py') and r['prior_results_sha']==h(p) and r['seed']==seed and r['seconds']>0
    assert all(r[k]==ref[k] for k in ('per_repo_bytes','per_repo_targets','original_other','transfer_bytes','transfer_targets','transfer_other','transfer_repo_digest','fit_windows','online_sha'))
    grid=r['strengths'];assert grid==[.05,.2,.31,.5,.65,.8,.9,.95] and set(r['runs'])=={'96','256'}
    for age in ('96','256'):
        cf=r['fits'][age];assert set(cf)=={'0','2','4','8'} and all(0<=w<=.99 for w in cf.values());print(seed,age,'original-panel arg fit by order (0=pooled):',cf)
        for panel,n,den in [('original',14,(3924,12746)),('transfer',32,(7962,29702))]:
            a=r['runs'][age][panel];base=ref['runs'][age][panel];assert set(a)=={'raw','fit','orderfit','global','per_order'}|{f'w{w:g}' for w in grid}
            for k,l in [('raw','raw'),('w0.2','fixed'),('global','global'),('per_order','per_order')]:assert a[k]==base[l];replay+=2*n
            for arm,loss in a.items(): assert set(loss)=={'arg_bits','other_bits'} and all(len(v)==n and all(math.isfinite(x) and x>=0 for x in v) for v in loss.values())
            # One lexical segment per panel row. Bayes marginal likelihood is the uniform mixture of whole-row expert likelihoods, not of per-bucket BPB/BPT.
            for i in range(n):
                total=lambda arm:a[arm]['arg_bits'][i]+a[arm]['other_bits'][i]
                expbits=[total(k) for k in ('raw','w0.05','w0.2','w0.5','w0.8')];best=min(expbits);evidence=best-math.log2(sum(2**(best-v) for v in expbits)/5);assert abs(evidence-total('global'))<1e-8
            if panel=='original':
                bits=lambda arm:sum(a[arm]['arg_bits']);assert bits('orderfit')<=bits('fit')+1e-8 and bits('fit')<=min(bits(f'w{w:g}') for w in grid)+1e-8
            ma,c,mb=r['mean_mass'][age][panel];assert {'original':7320,'transfer':17435}[panel]<=c<=sum(den)+n*1024 and 0<=min(ma,mb)<=max(ma,mb)<=.8*c
            print(seed,age,panel,'global/per-order mean posterior weights on ALL active predictors',round(ma/c,5),round(mb/c,5))
            print('fixed grid arg BPB / other BPT:',[(w,*[round(sum(a[f'w{w:g}'][k])/d,6) for k,d in zip(('arg_bits','other_bits'),den)]) for w in grid]);
            for arm,b in [('global','fit'),('per_order','orderfit'),('orderfit','fit'),('global','w0.8'),('global','w0.31')]:
                row=[]
                for k,d in zip(('arg_bits','other_bits'),den):
                    diff=[x-y for x,y in zip(a[arm][k],a[b][k])];row.extend([round(sum(diff)/d,7),sum(z<0 for z in diff)])
                print(seed,age,panel,arm,'minus',b,'arg BPB/wins, other BPT/wins',*row)
assert replay==1472;print(replay,'exact archived bit sums; both trajectories complete.')
