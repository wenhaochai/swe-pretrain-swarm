"""Isolate cooldown shape at equal discrete LR integral on the native replay."""
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import slope_confirmation as replay


def main(out):
    assert len(sys.argv)==3 and not hasattr(replay.M,'softcap_unit')
    linear=replay.T.lr_factor
    def cosine(t,total):
        return .5*(1-math.cos(math.pi*linear(t,total)))
    n=512; a=np.array([linear(i,n) for i in range(n)]); b=np.array([cosine(i,n) for i in range(n)])
    assert abs(a.sum()-b.sum())<1e-10 and a.max()==b.max()==1 and (np.diff(b)<=0).all() and cosine(n,n)==0 and not np.array_equal(a,b)
    replay.T.lr_factor=cosine
    with TemporaryDirectory() as tmp:
        f=Path(tmp)/'arm.json'; replay.main(f); arm=json.loads(f.read_text())
    ref=json.loads((Path(__file__).parent/'slope_confirmation.json').read_text()); keys=('seed','context','updates','targets_per_repo','panel_digest','fit_digest')
    assert arm['updates']==n and all(arm[k]==ref[k] for k in keys) and arm['checkpoints']['0']==ref['checkpoints']['0']
    curves={s:{name:r['checkpoints'][s]['raw'] for name,r in [('linear',ref),('cosine',arm)]} for s in ('0','128','512')}; end=curves['512']; d=np.subtract(end['cosine'],end['linear']); interval=np.quantile(np.random.default_rng(913).choice(d,(10000,len(d))).mean(1),[.025,.975]); result={k:arm[k] for k in keys}; result.update(lr_sums=[a.sum(),b.sum()],raw=curves,delta=float(d.mean()),wins=int((d<0).sum()),interval=interval.tolist())
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print('cosine minus linear',result['delta'],result['wins'],result['interval'],flush=True)


if __name__=='__main__': main(Path(sys.argv[2]))
