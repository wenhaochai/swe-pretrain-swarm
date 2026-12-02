"""Compare equal-update native fits at the same sum of nominal LR factors."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import slope_confirmation as replay


def main(out):
    assert sys.argv[3:]==['--budget-replication'] and not hasattr(replay.M,'softcap_unit')
    root=Path(__file__).parent; n=512; linear=replay.T.lr_factor
    short,long=(np.array([linear(i,total) for i in range(n)]) for total in (512,579))
    scale=float(long.sum()/short.sum()); assert scale>1 and np.isclose((short*scale).sum(),long.sum(),atol=1e-12,rtol=0)
    replay.T.lr_factor=lambda i,total:scale*linear(i,total)
    with TemporaryDirectory() as tmp:
        p=Path(tmp)/'fit.json'; replay.main(p); fit=json.loads(p.read_text())
    base,ext=[json.loads((root/f'budget_replication_{total}.json').read_text()) for total in (512,579)]
    assert fit['fit_digest']==base['fit_digest']==ext['prefix_digest'] and fit['updates']==base['updates']==512 and all(fit[k]==base[k]==ext[k] for k in ('seed','context','panel_digest','targets_per_repo')) and fit['raw']['0']==base['raw']['0']==ext['raw']['0']
    d=np.subtract(fit['raw']['512'],ext['raw']['512']); interval=np.quantile(np.random.default_rng(916).choice(d,(10000,len(d))).mean(1),[.025,.975]); fit.update(scale=scale,linear_sum=float(short.sum()),stretched_prefix_sum=float(long.sum()),primary_delta=float(d.mean()),wins=int((d<0).sum()),interval=interval.tolist())
    with out.open('x') as f: json.dump(fit,f,indent=2); f.write('\n')
    print(fit['primary_delta'],fit['wins'],fit['interval'],flush=True)


if __name__=='__main__': main(Path(sys.argv[2]))
