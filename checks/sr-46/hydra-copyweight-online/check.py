"""Validate exact controls and print reproducible paired, denominator-pooled results."""
import argparse, hashlib, json, math, sys
from pathlib import Path
assert sys.flags.isolated and not sys.flags.optimize
root=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--partial',action='store_true',help='check only completed, atomically saved endpoints');args=ap.parse_args()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
archive=Path('/workspace/hydra-causalcopy46'); transfer=Path('/workspace/hydra-repotransfer46'); assert sha(archive/'run.py')=='f0eaccf310b5e533c7043c70cf5ae98211383fd01c336d7bc3f575d9c17db5ea'
pins=['8293b790858cce4b3b427842ebd5c2b0433205a90fc078deb6635224ba4a6000','296fedda55cca2e0bdf1feec5d948de92659fcdb87e3d9a29a3640c163c70b1c']; checked=0;cells=[]
for seed,pin in zip((46211,46212),pins):
    p=root/f'{seed}.json';a=archive/p.name;b=transfer/f'{seed}-scaled.json'
    if args.partial and not p.exists():continue
    r=json.loads(p.read_bytes());old=json.loads(a.read_bytes());raw=json.loads(b.read_bytes()); assert sha(a)==pin and sha(b)==old['transfer_ref_sha']
    if args.partial and not r['runs']:continue
    assert r['source_sha256']==sha(root/'run.py') and r['online_sha']==sha(root/'online.py') and r['archive_sha']==pin
    assert r['grid']==[0,.05,.2,.5,.8] and r['cpu']==[{46211:25,46212:29}[seed]] and r['seed']==seed and r['arms']==['raw','fixed','global','per_order']
    for k in ('seed','arm','ref_sha','stage_sha256','steps','train_context','batch','fit_windows','vocab','transfer_repo_digest','old_repos_excluded','transfer_rows_scanned','per_repo_bytes','per_repo_targets','transfer_bytes','transfer_targets','transfer_other'):assert r[k]==old[k]==raw[k]
    if args.partial:
        assert sorted(map(int,r['runs'])) in ([96],[96,256])
    else:
        assert set(r['runs'])=={'96','256'} and r['seconds']>0
    for age,panels in r['runs'].items():
        assert set(panels)=={'original','transfer'}
        for panel,n,abytes,atoks,otoks in [('original',14,3924,1562,12746),('transfer',32,7962,3002,29702)]:
            arms=panels[panel];pref='per_repo' if panel=='original' else 'transfer'; dens=[r[pref+'_bytes'],r[panel+'_other']]
            assert all(len(v)==n and all(type(a)==int and a>=0 for a in v) for v in [*dens,r[pref+'_targets']]);assert list(map(sum,dens))==[abytes,otoks] and sum(r[pref+'_targets'])==atoks
            assert set(arms)==set(r['arms']) and arms['raw']==old['runs'][age][panel]['raw']==raw['runs'][age][panel] and arms['fixed']==old['runs'][age][panel]['ordered'];checked+=4*n
            cell=[]
            for key,bc in arms.items():
                assert set(bc)=={'arg_bits','other_bits'}
                fields=[]
                for bucket,den in zip(['arg_bits','other_bits'],dens):
                    v=bc[bucket];ref=arms['fixed'][bucket];assert len(v)==n and all(math.isfinite(x) and x>=0 for x in v)
                    diff=[x-y for x,y in zip(v,ref)];fields.extend((f'{sum(v)/sum(den):.7f}',f'{sum(diff)/sum(den):+.7f}',f'{sum(x<0 for x in diff)}/{n}'))
                cell.append([seed,age,panel,key,*fields]);
            cells.extend(cell)
print('seed age panel arm | arg BPB, delta vs fixed, repo wins | other BPT, delta vs fixed, repo wins')
for row in cells:print(*row)
if not args.partial:assert checked==736
print(f'{checked} exact per-repo bit sums across raw and fixed controls ({checked//2} each).', 'PARTIAL MODE' if args.partial else 'Both seeds and ages complete.')
