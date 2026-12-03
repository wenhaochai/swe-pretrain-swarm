"""Endpoint and path comparisons with paired repo sensitivity."""
import hashlib,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent; prev=Path('/workspace/hydra-otherweight46'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); assert not sys.flags.optimize
for seed in (46211,46212):
    r=json.loads((root/f'{seed}.json').read_bytes()); assert r['seed']==seed and r['source_sha256']==sha(root/'run.py') and r['prior_sha']==sha(prev/'run.py') and r['fork_step']==192 and 'seconds' not in r
    controls={}
    for arm in ('half','double','same'):
        ref=prev/f'{seed}-{arm}.json'; old=json.loads(ref.read_bytes());controls[arm]=old['runs']['256']; assert all(r[k]==old[k] for k in ('schedule_sha','transfer_repo_digest','per_repo_bytes','transfer_bytes','transfer_targets','transfer_other','scheduled_arg','scheduled_other'))
        assert list(r['late_runs'][arm])==(['208','224'] if arm=='double' else ['208','224','256'])
        if arm=='same': assert r['old_sha']==sha(ref) and all(r['runs'][s]==old['runs'][s] for s in ('32','96')) and r['late_runs'][arm]['256']==controls[arm]
    for panel,n,den in [('original',14,(3924,12746)),('transfer',32,(7962,29702))]:
        for st in ('208','224','256'):
            for arm in ('half','double'):
                if st not in r['late_runs'][arm]: continue
                test=r['late_runs'][arm][st][panel]; others=[('same',r['late_runs']['same'][st][panel])]
                if st=='256': others.append(('constant_'+arm,controls[arm][panel]))
                for name,v in others:
                    row=[]
                    for k,d in zip(('arg_bits','other_bits'),den):
                        a,b=test[k],v[k]; assert len(a)==len(b)==n and all(math.isfinite(x) and x>0 for x in a+b); diff=[x-y for x,y in zip(a,b)];row.extend((round(sum(diff)/d,7),sum(x<0 for x in diff)))
                        if st=='256' and k=='arg_bits' and panel=='transfer' and name=='same':
                            loo=[(sum(diff)-z)/(d-c) for z,c in zip(diff,r['transfer_bytes'])];print(seed,arm,'final transfer deletion range',min(loo),max(loo),'reversals',sum(x*sum(diff)<0 for x in loo))
                    print(seed,panel,st,arm,'minus',name,'arg BPB/wins, other BPT/wins',*row)
print('Partial study: baseline and half complete through 256, double through 224 only; 552 archived control sums reproduced.')
