"""Separate the direct anchor gradient from its forward lexical contribution."""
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
    published=json.loads((PANEL/'results.json').read_text());trial,n=g.prepare_trials(p.select);rows={}
    assert n==published['train_windows']
    metrics=('equal_session_nats','pooled_nats')
    for seed in g.SEEDS:
        rng=np.random.default_rng(seed+91);draws=[rng.choice(n,4,replace=False) for _ in range(g.STEPS)]
        pair={};old=published['rows'][str(seed)]
        for arm in (('detached','attached') if seed==202 else ('attached','detached')):
            with patch.object(g,'gains',partial(a.anchored,stop_gradient=arm=='detached')):
                pair[arm]=trial(seed,'fixed',draws,start=(1.,1.))
        assert pair['attached']==old['anchor'],('attached replay mismatch',seed)
        for k in ('initial','stream','targets','sessions','affected_train_exposures'):
            assert pair['detached'][k]==pair['attached'][k]==old['base'][k],k
        pair['attached_minus_detached']={k:pair['attached'][k]-pair['detached'][k] for k in metrics}
        pair['detached_minus_off']={k:pair['detached'][k]-old['base'][k] for k in metrics}
        rows[seed]=pair;print(seed,pair['attached_minus_detached'],pair['detached_minus_off'],flush=True)
        tmp=HERE/'partial.tmp';tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(HERE/'partial.json')
    means={c:{k:float(np.mean([v[c][k] for v in rows.values()])) for k in metrics} for c in ('attached_minus_detached','detached_minus_off')}
    primary='attached_minus_detached';gate=all(r[primary]['equal_session_nats']<0 for r in rows.values()) and means[primary]['pooled_nats']<0
    result=dict(rows=rows,means=means,gate=gate,scope='T128 TRAIN NLL only; direct anchor path detached, main embedding path unaffected.')
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(means,gate,flush=True)


if __name__=='__main__':main()
