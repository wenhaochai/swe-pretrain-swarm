"""Paired CPU isolation of a fixed pre-MLP lexical anchor; native TRAIN only."""
import hashlib
import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('gain_trial',HERE.parent/'residual-gain-decomposition/run.py')
g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
BASE_GAINS=g.gains


def select(n):
    old=np.random.default_rng(4912).choice(n,96,replace=False)
    fresh=np.random.default_rng(4951).choice(np.setdiff1d(np.arange(n),old),96,replace=False)
    expected=json.loads((HERE.parent/'learned-gain-fresh-panel/results.json').read_text())['meta']['ordered_session_hash']
    assert hashlib.sha256(fresh.astype('<i8').tobytes()).hexdigest()==expected
    return fresh


def anchored(model,arm,start,*,stop_gradient=False,active_layers=None):
    attention,mlp=BASE_GAINS(model,arm,start)
    weights=[id(blk.post_mlp_sconv) for blk in model.layers]; state=[]
    def capture(blk,args):
        assert not state
        x0=args[0].float()  # first block sees the normalized current-token embedding
        state.extend([x0.detach() if stop_gradient else x0,0])
    model.layers[0].register_forward_pre_hook(capture)
    def apply(x,*args):
        x0,i=state
        assert x.shape==x0.shape and id(args[4])==weights[i]
        y=mlp(x+.08*x0 if active_layers is None or i in active_layers else x,*args)
        if i+1==len(weights):state.clear()
        else:state[1]+=1
        return y
    return attention,apply


def main():
    trial,n=g.prepare_trials(select);rows={}
    for seed in g.SEEDS:
        rng=np.random.default_rng(seed+91);draws=[rng.choice(n,4,replace=False) for _ in range(g.STEPS)]
        pair={}
        for arm in (('anchor','base') if seed==202 else ('base','anchor')):
            with patch.object(g,'gains',anchored if arm=='anchor' else BASE_GAINS):
                pair[arm]=trial(seed,'fixed',draws,start=(1.,1.))
        for k in ('stream','initial','targets','sessions','affected_train_exposures'):
            assert pair['anchor'][k]==pair['base'][k]
        pair['delta']={k:pair['anchor'][k]-pair['base'][k] for k in ('equal_session_nats','pooled_nats')}
        rows[seed]=pair; print(seed,pair['delta'],flush=True)
        tmp=HERE/'partial.tmp';tmp.write_text(json.dumps(rows,indent=2)+'\n');tmp.replace(HERE/'partial.json')
    means={k:float(np.mean([r['delta'][k] for r in rows.values()])) for k in rows[seed]['delta']}
    gate=all(r['delta']['equal_session_nats']<0 for r in rows.values()) and means['pooled_nats']<0
    result=dict(rows=rows,means=means,gate=gate,train_windows=n,scope='Fixed 0.08 anchor vs disabled before MLP RMSNorm; no trainable anchor parameter. Reduced-width T128 TRAIN NLL, not official BPB.')
    (HERE/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(means,gate,flush=True)


if __name__=='__main__':main()
