"""Common repository bootstrap for the effect of fresh versus repeated crops on sharpening."""
import json,sys
from pathlib import Path
import numpy as np

old,new=map(Path,sys.argv[1:]); out=[]
for seed in (0,1):
    a,b=[json.loads((p/f'{seed}-long/stats.json').read_text()) for p in (old,new)]
    assert a['digest']==b['first_pass_digest'] and a['input_tokens']==b['input_tokens']==65536 and a['updates']==b['updates']==512
    rows=[np.array(json.loads((p/f'{seed}-long-{scale}/rows.json').read_text())) for p in (old,new) for scale in ('one','sharp')]; nb=rows[0][:,0]; assert all(np.array_equal(r[:,:2],rows[0][:,:2]) for r in rows) and len(nb)==24 and nb.sum()==151097
    r,s,f,g=[x[:,2] for x in rows]; draw=np.random.default_rng(49).integers(24,size=(5000,24)); rec=dict(seed=seed,argument_bytes=int(nb.sum()),targets=int(rows[0][:,1].sum()),cells=dict(zip(('repeat_one','repeat_sharp','fresh_one','fresh_sharp'),[x.sum()/nb.sum() for x in (r,s,f,g)])))
    for label,x in [('repeat_scale',s-r),('fresh_scale',g-f),('interaction',(g-f)-(s-r)),('fresh_at_one',f-r)]:
        rec[label]=dict(delta=x.sum()/nb.sum(),negative_repos=int((x<0).sum()),interval=np.quantile(x[draw].sum(1)/nb[draw].sum(1),[.025,.975]).tolist())
    out.append(rec); print(rec,flush=True)
with (new/'results.json').open('x') as stream: json.dump(out,stream,indent=2); stream.write('\n')
