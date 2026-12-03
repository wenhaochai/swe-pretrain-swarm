"""Report history and continuation effects at fixed counterpart rate."""
from pathlib import Path
import hashlib, json, math, sys
assert not sys.flags.optimize
root = Path(__file__).resolve().parent
base = Path('/workspace/hydra-projrate46')
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
load = lambda p: json.loads(p.read_bytes())
for seed in (46211,46212):
    cells = {}
    for first,second in [('unit','scaled'),('scaled','unit')]:
        ref = load(base/f'{seed}-{first}.json'); cells[first,first]=ref
        r = load(root/'results'/f'{seed}-{first}.json'); cells[first,second]=r
        assert r['initial_arm']==first and r['final_arm']==second and r['switch_after']==32 and r['seconds']>0
        assert r['parent_rate_sha']==sha(base/'run.py') and r['source_sha256']==sha(root/'run.py')
        lr={'unit':.002,'scaled':.002*(.5/math.sqrt(160))}; assert r['projection_lr']==lr[first] and r['final_projection_lr']==lr[second]
        assert r['seed']==ref['seed']==seed and r['runs']['32']==ref['runs']['32'] and r['projection_norms']['32']==ref['projection_norms']['32']
        assert list(r['runs'])==['32','96','256'] and all(r[k]==ref[k] for k in ('per_repo_bytes','other_tokens','per_repo_targets','archive_sha','setup_sha'))
    for step in ('96','256'):
        for a,b in [(('unit','scaled'),('scaled','scaled')),(('unit','unit'),('scaled','unit')),(('unit','unit'),('unit','scaled')),(('scaled','unit'),('scaled','scaled'))]:
            row=[]
            for k,den in [('arg_bits',3924),('other_bits',12746)]:
                x,y=[cells[c]['runs'][step][k] for c in (a,b)]; assert len(x)==len(y)==14 and all(math.isfinite(v) and v>0 for v in x+y)
                ds=[v-w for v,w in zip(x,y)]; row.extend((round(sum(ds)/den,7),sum(v<0 for v in ds)))
            print(seed,step,'/'.join(a),'minus','/'.join(b),'arg BPB/wins, other BPT/wins',*row)
print('Verified both initial-rate replays in both seeds and all post-switch cells.')
