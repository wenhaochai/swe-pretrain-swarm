"""Compare monotone and late-wide local windows; persist each arm before aggregation."""
import json, sys
from pathlib import Path
import numpy as np
import torch

prior = Path(__file__).resolve().parents[1]/'static-window-crossover'
sys.path.insert(0, str(prior))
import run as X

seed = int(sys.argv[1]); root = Path(sys.argv[2]); assert seed in (0,1)
torch.set_num_threads(1); crops, windows = X.samples(); cells = []
orders = [X.orders[1], (4,8,8,16,32,-1)]
assert sorted(orders[0]) == sorted(orders[1]) and orders[0][-2:] == orders[1][-2:]
for label, order in zip(('control','monotone'), orders):
    dest = root/f'{seed}-{label}.json'
    if dest.exists():
        rows = np.array(json.loads(dest.read_text()))
    else:
        net = X.fit(seed, order, crops); rows = X.evaluate(net, order, windows)
        assert rows.shape == (24,2) and np.isfinite(rows).all()
        tmp = dest.with_suffix('.tmp'); tmp.write_text(json.dumps(rows.tolist())); tmp.replace(dest)
    cells.append(rows)
a,b = cells; n = a[:,1]; assert np.array_equal(n,b[:,1]) and n.sum()==2950
ref = json.loads((prior/f'seed-{seed}.json').read_text()); assert abs(a[:,0].sum()/n.sum()-ref['cells'][3]) < 1e-9
delta = b[:,0]-a[:,0]; draw = np.random.default_rng(49).integers(24,size=(5000,24))
r = dict(seed=seed, target_bytes=int(n.sum()), control=a[:,0].sum()/n.sum(), monotone=b[:,0].sum()/n.sum(), delta=delta.sum()/n.sum(), wins=int((delta<0).sum()), ci=np.quantile(delta[draw].sum(1)/n[draw].sum(1),[.025,.975]).tolist())
with (root/f'{seed}-result.json').open('x') as f: json.dump(r,f,indent=2); f.write('\n')
print(r,flush=True)
