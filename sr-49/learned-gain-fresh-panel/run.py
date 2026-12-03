"""Replicate learned-gain initialization contrast on fresh TRAIN sessions."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('gain_trial',HERE.parent/'residual-gain-decomposition/run.py')
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)


def main():
    meta={}
    def select(n):
        old=np.random.default_rng(4912).choice(n,96,replace=False)
        pool=np.setdiff1d(np.arange(n),old);docs=np.random.default_rng(4951).choice(pool,96,replace=False)
        assert len(set(docs)&set(old))==0
        meta['ordered_session_hash']=hashlib.sha256(docs.astype('<i8').tobytes()).hexdigest()
        return docs
    trial,n=g.prepare_trials(select);rows={}
    for seed in g.SEEDS:
        rng=np.random.default_rng(seed+91);draws=[rng.choice(n,4,replace=False) for _ in range(g.STEPS)]
        pair={}
        for arm in (('ratio','unit') if seed==202 else ('unit','ratio')):
            pair[arm]=trial(seed,'learned',draws,start=(2.,.5) if arm=='ratio' else (1.,1.))
        for k in ('stream','initial','targets','sessions','affected_train_exposures'):
            assert pair['ratio'][k]==pair['unit'][k],k
        pair['delta']={k:pair['ratio'][k]-pair['unit'][k] for k in ('equal_session_nats','pooled_nats')}
        rows[seed]=pair;print(seed,pair['delta'],flush=True)
        tmp=HERE/'partial.json.tmp'
        tmp.write_text(json.dumps(dict(meta=meta,train_windows=n,rows=rows),indent=2)+'\n')
        tmp.replace(HERE/'partial.json')
    delta=[r['delta'] for r in rows.values()];means={k:float(np.mean([d[k] for d in delta])) for k in delta[0]}
    passed=all(d['equal_session_nats']<0 for d in delta) and means['pooled_nats']<0
    result=dict(meta=meta,train_windows=n,means=means,gate=bool(passed),rows=rows,scope='New session rows, not necessarily disjoint repositories. T128 reduced-width TRAIN NLL; no official BPB.')
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(means,passed,flush=True)


if __name__=='__main__':main()
