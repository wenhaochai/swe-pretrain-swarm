"""Verify archived control replay and report paired, byte-pooled readout contrasts."""
from pathlib import Path
import hashlib,json,math,sys
root=Path(__file__).resolve().parent
prior=Path(sys.argv[1]) if len(sys.argv)>1 else Path('/workspace/hydra-repotransfer46')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not sys.flags.optimize
counts=None; replay=0
for seed in (46211,46212):
    r=json.loads((root/f'{seed}.json').read_bytes()); p=prior/f'{seed}-scaled.json'; old=json.loads(p.read_bytes())
    assert r['source_sha256']==sha(root/'run.py') and r['copy_source_sha']==sha(root/'lookup.py') and r['transfer_ref_sha']==sha(p)
    assert r['seed']==seed and r['seconds']>0 and set(r['runs'])=={'96','256'} and r['mix']==.2
    assert all(r[k]==old[k] for k in ('per_repo_bytes','per_repo_targets','transfer_bytes','transfer_targets','transfer_other','transfer_repo_digest','arm','fit_windows'))
    if counts is not None:assert counts==r['counts']
    counts=r['counts']
    for panel,n,ab,at,ot in [('original',14,3924,1562,12746),('transfer',32,7962,3002,29702)]:
        targets=r['per_repo_targets' if panel=='original' else 'transfer_targets']; sizes=r['per_repo_bytes' if panel=='original' else 'transfer_bytes']; cs=counts[panel]
        assert len(cs)==len(targets)==len(sizes)==n and sum(targets)==at and sum(sizes)==ab
        assert all(len(c)==4 and all(type(i)==int for i in c) and 0<=c[2]<=c[0]<=t and 0<=c[3]<=c[1] for c,t in zip(cs,targets))
        tot=list(map(sum,zip(*cs)));assert tot[1]<=ot
        if panel=='transfer':assert sum(r['transfer_other'])==ot and all(c[1]<=t for c,t in zip(cs,r['transfer_other']))
        if seed==46211:print(panel,'active arg/other and correct arg/other:',*tot)
        for age in ('96','256'):
            arms=r['runs'][age][panel];assert set(arms)=={'ordered','rotated','raw'} and arms['raw']==old['runs'][age][panel];replay+=2*n
            for ref in ('raw','rotated'):
                fields=[]
                for key,d in [('arg_bits',ab),('other_bits',ot)]:
                    a,b=arms['ordered'][key],arms[ref][key];assert len(a)==len(b)==n and all(math.isfinite(x) and x>=0 for x in a+b)
                    dif=[x-y for x,y in zip(a,b)];fields.extend((f'{sum(dif)/d:+.7f}',sum(x<0 for x in dif)))
                print(seed,panel,age,'ordered minus',ref,'arg BPB / repo wins, other BPT / repo wins:',*fields)
assert replay==368;print(replay,'archived neural bit sums replayed exactly.')
