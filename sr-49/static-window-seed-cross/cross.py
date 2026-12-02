"""Complete the missing init-by-training-stream cells of the window order comparison."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here.parent/'static-window-crossover'), str(here.parent/'static-window-replication')]
import run as X
from two_panels import panel

root, reference = map(Path, sys.argv[1:]); torch.set_num_threads(1); X.panel = panel
crops, windows = X.samples(); assert len(windows)==48
counts=np.array([sum(len(j) for _,j in blocks) for blocks in windows]); assert counts[:24].sum()==2950 and counts[24:].sum()==2901

def summary(a,b):
    delta=b[:,0]-a[:,0]; n=a[:,1]; draws=np.random.default_rng(49).integers(len(n),size=(5000,len(n)))
    return dict(bytes=int(n.sum()),late_minus_early=delta.sum()/n.sum(),wins=int((delta<0).sum()),ci=np.quantile(delta[draws].sum(1)/n[draws].sum(1),[.025,.975]).tolist())

cells=[]
for init,data in [(0,0),(1,1),(0,1),(1,0)]:
    # Preserve the original fit() exactly: map the 96 unique entries it requests
    # to the data seed's entries in order, without altering the initializer seed.
    picks=lambda s: np.random.default_rng(s+491).choice(len(crops),96,replace=False)
    inputs=crops.clone(); inputs[picks(init)]=crops[picks(data)]; assert torch.equal(inputs[picks(init)],crops[picks(data)])
    matrices=[]
    for label,order in zip(('early','late'),X.orders,strict=True):
        stem=f'{init}-{data}-{label}'; row=(reference/f'{init}-{label}.json' if init==data else root/f'{stem}.json')
        if not row.exists():
            assert init!=data; ck=root/f'{stem}.pt'
            if ck.exists():
                cfg,sd=torch.load(ck,map_location='cpu',weights_only=True); net=X.M.MHGAU(cfg); net.load_state_dict(sd); net.eval()
            else:
                net=X.fit(init,order,inputs); tmp=ck.with_suffix('.pending'); torch.save((net.c,net.state_dict()),tmp); tmp.replace(ck)
            scores=X.evaluate(net,order,windows); tmp=row.with_suffix('.pending'); tmp.write_text(json.dumps(scores.tolist())); tmp.replace(row)
        m=np.array(json.loads(row.read_text())); assert m.shape==(48,2) and np.isfinite(m).all() and np.array_equal(m[:,1],counts); matrices.append(m)
    a,b=matrices; cell=dict(init=init,data=data,crop_digest=hashlib.sha256(inputs[picks(init)].numpy().tobytes()).hexdigest(),pooled=summary(a,b),first=summary(a[:24],b[:24]),second=summary(a[24:],b[24:])); cells.append(cell); print(cell,flush=True)
assert cells[0]['crop_digest']==cells[3]['crop_digest'] and cells[1]['crop_digest']==cells[2]['crop_digest'] and cells[0]['crop_digest']!=cells[1]['crop_digest']
with (root/'results.json').open('x') as f:json.dump(cells,f,indent=2); f.write('\n')
