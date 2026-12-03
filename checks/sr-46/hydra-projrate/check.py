"""Validate both multiplier arms, exact archived unit replay and the absent comparison."""
import hashlib,json,math,sys
from pathlib import Path
root=Path(__file__).resolve().parent; age=Path('/workspace/hydra-rescal-age46'); mem=Path('/workspace/hydra-memoryage46');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); assert not sys.flags.optimize
pins={46211:('5c965fbbb753e1307353b50adefe87d8f4c2c3752b1cd61725c63cb6242168ff','bf206549466ea7a2b39b6b4572dc7f4f9e5ccacf09bc071b5249bfd352419feb'),46212:('e85358a3293197ad3069eb07adec488f82a73176314c634ad2e81e38abda2c08','747e2a13170ac1bea31f4c8d3c2e9651915bb1d7c79af0195b838c301079185c')}
for seed,hs in pins.items():
    paths=(age/f'seed{seed}.json',mem/f'{seed}-absent.json'); assert tuple(map(sha,paths))==hs; old,absent=[json.loads(q.read_bytes()) for q in paths]; cells={}
    for arm in ('unit','scaled'):
        r=json.loads((root/f'{seed}-{arm}.json').read_bytes()); m=1 if arm=='unit' else .5/math.sqrt(160); assert r['arm']==arm and r['seed']==seed and r['setup_sha']==sha(mem/'run.py') and r['source_sha256']==sha(root/'run.py') and r['archive_sha']==hs[0] and r['multiplier']==m and r['projection_lr']==.002*m and r['seconds']>0
        assert r['per_repo_bytes']==old['per_repo_bytes']==absent['per_repo_bytes'] and r['other_tokens']==old['other_tokens']==absent['other_tokens']; assert sum(r['per_repo_bytes'])==3924 and sum(r['other_tokens'])==12746; assert list(r['runs'])==['32','96','256'] and all(math.isfinite(v) and v>0 for v in r['projection_norms'].values()); cells[arm]=r
    for st in ('32','96','256'):
        scores={arm:r['runs'][st] for arm,r in cells.items()}; assert scores['unit']==old['runs'][st]['raw']; scores['absent']=absent['runs'][st]['native']; print(seed,st,'projection norm (scaled,unit)',*[round(cells[a]['projection_norms'][st],5) for a in ('scaled','unit')]);
        for control in ('unit','absent'):
            row=[]
            for k,den in [('arg_bits',3924),('other_bits',12746)]:
                a,b=scores['scaled'][k],scores[control][k]; assert len(a)==len(b)==14 and all(math.isfinite(x) and x>0 for x in a+b); ds=[x-y for x,y in zip(a,b)];row.extend([round(sum(ds)/den,7),sum(x<0 for x in ds)])
            print(seed,st,'scaled minus',control,'arg BPB/wins, other BPT/wins',*row)
print('All four trajectories complete; 168 unit-control per-repo bit sums replayed exactly.')
