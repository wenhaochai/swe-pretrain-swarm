"""Offline replay and paired comparison, all rates pooled, negative means better."""
import hashlib,json,math,sys
from pathlib import Path
p=Path(__file__).resolve().parent; sha=lambda q:hashlib.sha256(q.read_bytes()).hexdigest(); assert not sys.flags.optimize
partial=sys.argv[1:]==['--partial']; assert len(sys.argv)==1 or partial
for seed in (46211,46212):
    arch=Path('/workspace/hydra-rescal-age46')/f'seed{seed}.json'; ref=json.loads(arch.read_bytes()); sums={}
    for arm in ('learned','zero','absent'):
        r=json.loads((p/f'{seed}-{arm}.json').read_bytes()); assert (partial or r['seconds']>0) and r['seed']==seed and r['arm']==arm and r['steps']==256 and r['archive_sha']==sha(arch) and r['source_sha256']==sha(p/'run.py'); n=[r['per_repo_bytes'],r['other_tokens']]; assert n==[ref['per_repo_bytes'],ref['other_tokens']] and list(map(sum,n))==[3924,12746]; assert list(r['runs'])==(['32','96','256'][:len(r['runs'])] if partial else ['32','96','256'])
        for st,c in r['runs'].items():
            assert set(c)==({'native','mute','drop'} if arm=='learned' else {'native'}); d=sums.setdefault(st,{})
            for k,v in c.items():
                assert set(v)=={'arg_bits','other_bits'} and all(len(x)==14 and all(math.isfinite(b) and b>0 for b in x) for x in v.values()); d[arm if k=='native' else k]=v
            if arm=='learned': assert c['native']==ref['runs'][st]['raw']
    for st,d in sums.items():
        for left,right in [('learned','zero'),('zero','absent'),('learned','absent'),('mute','learned'),('drop','learned')]:
            if left not in d or right not in d: assert partial; continue
            row=[]
            for key,den in zip(('arg_bits','other_bits'),n):
                delta=[x-y for x,y in zip(d[left][key],d[right][key])];row.extend([round(sum(delta)/sum(den),6),sum(v<0 for v in delta)])
            print(seed,st,left,'minus',right,*row)
print('Verified the available checkpoint cells only.' if partial else 'Verified all six complete trajectories; 168 exact archived baseline bit sums.')
