"""Aggregate the logit-tangent comparison over paired held TRAIN repositories."""
import json, sys
from pathlib import Path
import numpy as np

root=Path(sys.argv[1]); control=sys.argv[2]; assert control in ("capped","uncapped"); out=[]
for seed in (0,1):
    arms=[root/f'{seed}-{arm}' for arm in (control,'tangent')]; a,b=[json.loads((p/'stats.json').read_text()) for p in arms]
    assert all(a[k]==b[k] for k in ('seed','input_tokens','updates','digest')) and a['updates']==128
    x,y=[np.array(json.loads((p/'rows.json').read_text())) for p in arms]; assert np.array_equal(x[:,:2],y[:,:2]); nb=x[:,0]; delta=y[:,2]-x[:,2]
    draw=np.random.default_rng(49).integers(len(x),size=(5000,len(x))); out.append(dict(seed=seed,argument_bytes=int(nb.sum()),targets=int(x[:,1].sum()),control_arm=control,control_bpb=x[:,2].sum()/nb.sum(),tangent=y[:,2].sum()/nb.sum(),delta=delta.sum()/nb.sum(),tangent_wins=int((delta<0).sum()),interval=np.quantile(delta[draw].sum(1)/nb[draw].sum(1),[.025,.975]).tolist()))
with (root/f'{control}-results.json').open('x') as f: json.dump(out,f,indent=2); f.write('\n')
print(out)
