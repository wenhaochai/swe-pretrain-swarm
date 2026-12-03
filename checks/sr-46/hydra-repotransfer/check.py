"""Check data isolation metadata, exact S2 replays, and independent transfer contrasts."""
import hashlib, json, math, sys
from pathlib import Path
root=Path(__file__).resolve().parent; ws=Path('/workspace'); sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); assert not sys.flags.optimize
pins={46211:{'unit':'1afd1872e37fb97538b40f873d12981d9330cef907a8503e7e1e06a3e89ba026','scaled':'3ba3d6e5f450ae0ec27ed4c909bcd26dc1b4e20010332f82d41d35b2851af865','absent':'bf206549466ea7a2b39b6b4572dc7f4f9e5ccacf09bc071b5249bfd352419feb'},46212:{'unit':'e73b0e715311d569e759854fd9e37c022ceb4a32462b7af206e35cc727aa4aa3','scaled':'88635c9b94cff7c4f6c7f977df869a123ec931c478a21077e78d881c6cd34299','absent':'747e2a13170ac1bea31f4c8d3c2e9651915bb1d7c79af0195b838c301079185c'}}
metadata=None
for seed, pm in pins.items():
    scores={}
    for arm,pin in pm.items():
        name=f'{seed}-{arm}.json'; ref=(ws/('hydra-memoryage46' if arm=='absent' else 'hydra-projrate46'))/name
        r=json.loads((root/name).read_bytes()); assert r['source_sha256']==sha(root/'run.py') and r['ref_sha']==pin==sha(ref) and r['seed']==seed and r['arm']==arm and r['seconds']>0
        old=json.loads(ref.read_bytes()); assert list(r['runs'])==['32','96','256'] and r['fit_windows']==1469 and r['vocab']==2048 and r['old_repos_excluded']>=166
        info=[r[k] for k in ('transfer_repo_digest','transfer_rows_scanned','old_repos_excluded','transfer_bytes','transfer_targets','transfer_other')]; assert metadata is None or info==metadata; metadata=info
        assert all(len(v)==32 and min(v)>0 for v in info[3:]); den=[sum(v) for v in info[3:]]
        for step in r['runs']:
            prev=old['runs'][step]; assert r['runs'][step]['original']==(prev['native'] if arm=='absent' else prev)
            assert all(len(v)==32 and all(math.isfinite(x) and x>0 for x in v) for v in r['runs'][step]['transfer'].values())
        scores[arm]=r['runs']
    print(seed,'new panel bytes / args / other',*den,'old repos excluded',info[2],'rows inspected',info[1]);
    for step in ('32','96','256'):
        for left,right in [('unit','scaled'),('scaled','absent'),('unit','absent')]:
            row=[]
            for bucket,n in [('arg_bits',den[0]),('other_bits',den[2])]:
                a,b=[scores[k][step]['transfer'][bucket] for k in (left,right)]; delta=[x-y for x,y in zip(a,b)]; row.extend([round(sum(delta)/n,7),sum(x<0 for x in delta)])
            print(seed,step,left,'minus',right,'arg BPB/wins, other BPT/wins',*row)
print('Six complete trajectories; all 504 original-panel sums replayed exactly.')
