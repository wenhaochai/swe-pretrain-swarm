"""Initialize only the learned decoder skip gains differently; retain four matched unit controls."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

here=Path(__file__).resolve().parent
sys.path[:0]=[str(here.parent/'static-window-crossover'),str(here.parent/'static-window-replication')]
import run as X
from two_panels import panel

root,diag,cross=map(Path,sys.argv[1:]); torch.set_num_threads(1); X.panel=panel
crops,windows=X.samples(); counts=np.array([sum(len(j) for _,j in blocks) for blocks in windows]); assert len(counts)==48 and counts.sum()==5851
original=X.M.MHGAU.reset_parameters
@torch.no_grad()
def half_init(self,seed=1337):
    original(self,seed); params=[b.skip_scale for b in self.layers if b.skip_scale is not None]; assert len(params)==3
    for p in params:
        assert p.requires_grad and torch.all(p==1); p.fill_(.5)
X.M.MHGAU.reset_parameters=half_init
all_cells=[]
for init,data in [(0,0),(1,1),(0,1),(1,0)]:
    pick=lambda s: np.random.default_rng(s+491).choice(len(crops),96,replace=False)
    inp=crops.clone(); inp[pick(init)]=crops[pick(data)]; assert torch.equal(inp[pick(init)],crops[pick(data)])
    order=X.orders[0]; ck=root/f'{init}-{data}.pt'; row=root/f'{init}-{data}-rows.json'
    if not row.exists():
        if ck.exists():
            cfg,sd=torch.load(ck,map_location='cpu',weights_only=True); net=X.M.MHGAU(cfg); net.load_state_dict(sd); net.eval()
        else:
            net=X.fit(init,order,inp); tmp=ck.with_suffix('.pending'); torch.save((net.c,net.state_dict()),tmp); tmp.replace(ck)
        m=X.evaluate(net,order,windows); tmp=row.with_suffix('.pending'); tmp.write_text(json.dumps(m.tolist())); tmp.replace(row)
    control=(diag/f'{init}-early.json') if init==data else (cross/f'{init}-{data}-early.json'); a,b=[np.array(json.loads(p.read_text())) for p in (control,row)]; assert a.shape==b.shape==(48,2) and all(np.array_equal(v[:,1],counts) for v in (a,b)) and np.isfinite(b).all()
    d=b[:,0]-a[:,0]; draw=np.random.default_rng(49).integers(48,size=(5000,48)); r=dict(init=init,data=data,bytes=int(counts.sum()),unit=a[:,0].sum()/counts.sum(),half=b[:,0].sum()/counts.sum(),delta=d.sum()/counts.sum(),wins=int((d<0).sum()),ci=np.quantile(d[draw].sum(1)/counts[draw].sum(1),[.025,.975]).tolist());all_cells.append(r);print(r,flush=True)
with (root/'results.json').open('x') as f:json.dump(all_cells,f,indent=2);f.write('\n')
