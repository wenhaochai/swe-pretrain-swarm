"""Reproduce original matched BPBs before testing on the second disjoint panel."""
import json, sys
from pathlib import Path
import numpy as np
import torch

here = Path(__file__).resolve().parent
prior = here.parent/'static-window-crossover'
sys.path[:0] = [str(prior),str(here)]
import run as X
from two_panels import panel

seed = int(sys.argv[1]); root = Path(sys.argv[2]); assert seed in (0,1)
torch.set_num_threads(1)
X.panel = panel
crops, windows = X.samples(); assert len(windows)==48
ref = json.loads((prior/f'seed-{seed}.json').read_text()); arms=[]
for i,(label,order) in enumerate(zip(('early','late'),X.orders,strict=True)):
    weights=root/f'{seed}-{label}.pt'; rows=root/f'{seed}-{label}.json'
    if not rows.exists():
        if weights.exists():
            cfg,sd=torch.load(weights,map_location='cpu',weights_only=True)
            net=X.M.MHGAU(cfg); net.load_state_dict(sd); net.eval()
        else:
            net=X.fit(seed,order,crops); tmp=weights.with_suffix('.tmp'); torch.save((net.c,net.state_dict()),tmp); tmp.replace(weights)
        a=X.evaluate(net,order,windows); assert np.isfinite(a).all()
        tmp=rows.with_suffix('.tmp'); tmp.write_text(json.dumps(a.tolist())); tmp.replace(rows)
    a=np.array(json.loads(rows.read_text())); assert a.shape==(48,2); first=a[:24].sum(0)
    assert first[1]==2950 and abs(first[0]/first[1]-ref['cells'][i*3])<1e-9
    arms.append(a[24:]); print(seed,label,'original BPB reproduced',flush=True)
a,b=arms; n=a[:,1]; assert np.array_equal(n,b[:,1]) and (n>0).all(); delta=b[:,0]-a[:,0]
draw=np.random.default_rng(49).integers(24,size=(5000,24))
r=dict(seed=seed,target_bytes=int(n.sum()),early=a[:,0].sum()/n.sum(),late=b[:,0].sum()/n.sum(),delta=delta.sum()/n.sum(),wins=int((delta<0).sum()),ci=np.quantile(delta[draw].sum(1)/n[draw].sum(1),[.025,.975]).tolist())
with (root/f'{seed}-result.json').open('x') as f: json.dump(r,f,indent=2); f.write('\n')
print(r,flush=True)
