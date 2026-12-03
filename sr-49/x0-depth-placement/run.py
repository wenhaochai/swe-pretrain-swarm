"""Compare three early vs three late pre-MLP anchors, native TRAIN only."""
from functools import partial
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
PANEL=HERE.parent/'fixed-x0-independent-panel'
spec=importlib.util.spec_from_file_location('second_panel',PANEL/'run.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
a=p.a;g=a.g


def main():
    pub=json.loads((PANEL/'results.json').read_text());trial,n=g.prepare_trials(p.select);assert n==pub['train_windows']
    metrics=('equal_session_nats','pooled_nats');layers={'early':(0,1,2),'late':(3,4,5)};rows={}
    contrasts=[('late','early'),('early','base'),('late','base'),('early','anchor'),('late','anchor')]
    for seed in g.SEEDS:
        rng=np.random.default_rng(seed+91);draws=[rng.choice(n,4,replace=False) for _ in range(g.STEPS)]
        arms={k:pub['rows'][str(seed)][k] for k in ('base','anchor')}
        for arm in (('early','late') if seed!=202 else ('late','early')):
            with patch.object(g,'gains',partial(a.anchored,active_layers=layers[arm])):
                arms[arm]=trial(seed,'fixed',draws,start=(1.,1.))
        for k in ('initial','stream','targets','sessions','affected_train_exposures'):
            assert len({v[k] for v in arms.values()})==1,k
        delta={u+'-'+v:{k:arms[u][k]-arms[v][k] for k in metrics} for u,v in contrasts}
        rows[seed]=dict(arms=arms,delta=delta);print(seed,delta,flush=True)
        tmp=HERE/'partial.tmp';tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(HERE/'partial.json')
    means={c:{k:float(np.mean([r['delta'][c][k] for r in rows.values()])) for k in metrics} for c in delta}
    gate=all(r['delta']['late-early']['equal_session_nats']<0 for r in rows.values()) and means['late-early']['pooled_nats']<0
    result=dict(layers=layers,rows=rows,means=means,gate=gate,scope='T128 TRAIN NLL; late placement includes sole global-attention block. Base and all-layer anchor from published paired runs.')
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(means,gate,flush=True)


if __name__=='__main__':main()
