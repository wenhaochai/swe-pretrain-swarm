"""Paired repository contrasts for a fixed-scale crossover and a distinct sharpening arm."""
import json,sys
from pathlib import Path
import numpy as np

root,identity,tangent=map(Path,sys.argv[1:]); results=[]
for seed in (0,1):
    a=identity/f'{seed}-parallel'; b=tangent/f'{seed}-tangent'; c=root/f'{seed}-sharp'
    stats=[json.loads((d/'stats.json').read_text()) for d in (a,b,c)]
    assert all(all(s[k]==stats[0][k] for k in ('seed','updates','input_tokens','digest')) for s in stats)
    dirs=[a,b,root/f'{seed}-low-at-one',root/f'{seed}-one-at-low',c]; rows=[np.array(json.loads((d/'rows.json').read_text())) for d in dirs]; assert all(np.array_equal(r[:,:2],rows[0][:,:2]) for r in rows)
    nb=rows[0][:,0]; assert len(nb)==24 and nb.sum()==151097; bits=[r[:,2] for r in rows]; draw=np.random.default_rng(49).integers(len(nb),size=(5000,len(nb))); out=dict(seed=seed,nbytes=int(nb.sum()),targets=int(rows[0][:,1].sum()),cells=dict(zip(('identity','low','low_at_one','one_at_low','sharp'),[x.sum()/nb.sum() for x in bits])))
    for label,d in [('train_effect_at_one',bits[2]-bits[0]),('score_effect_on_low',bits[1]-bits[2]),('score_effect_on_identity',bits[3]-bits[0]),('sharp_minus_identity',bits[4]-bits[0])]:
        out[label]=dict(delta=d.sum()/nb.sum(),negative_repos=int((d<0).sum()),interval=np.quantile(d[draw].sum(1)/nb[draw].sum(1),[.025,.975]).tolist())
    results.append(out)
with (root/'results.json').open('x') as f: json.dump(results,f,indent=2); f.write('\n')
print(results,flush=True)
