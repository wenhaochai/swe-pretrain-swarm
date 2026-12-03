"""T512 fixed embedding anchor; same TRAIN panel as the disjoint T128 replication."""
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('second_panel',HERE.parent/'fixed-x0-independent-panel/run.py')
p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
a=p.a;g=a.g


def main():
    g.T=g.fixture.T=512
    trial,n=g.prepare_trials(p.select,tail_from=128);rows={}
    metrics=('equal_session_nats','pooled_nats','tail_equal_session_nats','tail_pooled_nats')
    for seed in g.SEEDS:
        rng=np.random.default_rng(seed+91);draws=[rng.choice(n,4,replace=False) for _ in range(g.STEPS)];pair={}
        for arm in (('anchor','base') if seed==202 else ('base','anchor')):
            with patch.object(g,'gains',a.anchored if arm=='anchor' else a.BASE_GAINS):
                pair[arm]=trial(seed,'fixed',draws,start=(1.,1.))
        for k in ('initial','stream','sessions','targets','tail_sessions','tail_targets','affected_train_exposures'):
            assert pair['base'][k]==pair['anchor'][k],k
        assert 0<pair['base']['tail_targets']<pair['base']['targets']
        pair['delta']={k:pair['anchor'][k]-pair['base'][k] for k in metrics};rows[seed]=pair
        print(seed,pair['delta'],flush=True)
        tmp=HERE/'partial.tmp';tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(HERE/'partial.json')
    means={k:float(np.mean([r['delta'][k] for r in rows.values()])) for k in metrics}
    gate=all(r['delta']['equal_session_nats']<0 for r in rows.values()) and means['pooled_nats']<0
    result=dict(context=g.T,tail_from=128,steps=g.STEPS,train_windows=n,rows=rows,means=means,gate=gate)
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(means,gate,flush=True)


if __name__=='__main__':main()
