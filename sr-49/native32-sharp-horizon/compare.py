"""Paired repository effects for fixed 1.25 sharpening, with a horizon interaction."""
import json, sys
from pathlib import Path
import numpy as np

identity,sharp,root=map(Path,sys.argv[1:]); out=[]
for seed in (0,1):
    dirs=[identity/f'{seed}-parallel',root/f'{seed}-identity-sharp',root/f'{seed}-sharp-identity',sharp/f'{seed}-sharp',root/f'{seed}-long-one',root/f'{seed}-long-sharp']
    rows=[np.array(json.loads((d/'rows.json').read_text())) for d in dirs]; assert all(np.array_equal(rows[0][:,:2],r[:,:2]) for r in rows); nb=rows[0][:,0]; assert len(nb)==24 and nb.sum()==151097
    a,b,c,d,e,f=[r[:,2] for r in rows]; draw=np.random.default_rng(49).integers(24,size=(5000,24)); res=dict(seed=seed,bpb=[float(x.sum()/nb.sum()) for x in (a,b,c,d,e,f)])
    for name,x in [('score_only_short',b-a),('train_at_sharp',d-b),('train_at_one',c-a),('score_only_long',f-e),('horizon_interaction',(f-e)-(b-a))]:
        res[name]=dict(delta=x.sum()/nb.sum(),negative_repos=int((x<0).sum()),interval=np.quantile(x[draw].sum(1)/nb[draw].sum(1),[.025,.975]).tolist())
    print(res,flush=True); out.append(res)
with (root/'results.json').open('x') as stream: json.dump(out,stream,indent=2); stream.write('\n')
