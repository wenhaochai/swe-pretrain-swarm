"""Pair the queued architecture against its native parallel control on held TRAIN."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--seed',type=int,choices=(0,1),required=True);a=p.parse_args()
    here=Path(__file__).resolve().parent; recipe=here.parent/'native32-local-ladder/recipe'; a.out.mkdir(exist_ok=True);dirs=[]
    for arm in ('full','ladder'):
        dst=a.out/f'{a.seed}-{arm}';dirs.append(dst)
        subprocess.run([sys.executable,'-IB',str(here/'train_score.py'),str(recipe),str(a.seed),str(dst),'--arm',arm],check=True)
    x,y=[json.loads((d/'stats.json').read_text()) for d in dirs];assert all(x[k]==y[k] for k in ('seed','updates','input_tokens','digest','init_sha')) and x['updates']==64 and x['input_tokens']==32768
    u,g=[np.asarray(json.loads((d/'rows.json').read_text())) for d in dirs];assert np.array_equal(u[:,:2],g[:,:2])
    nb=u[:,0];delta=g[:,2]-u[:,2];ix=np.random.default_rng(49).integers(len(u),size=(5000,len(u)))
    r=dict(seed=a.seed,updates=x['updates'],input_tokens=x['input_tokens'],repos=len(nb),argument_bytes=int(nb.sum()),argument_targets=int(u[:,1].sum()),full_ladder_bpb=[t[:,2].sum()/nb.sum() for t in (u,g)],delta=delta.sum()/nb.sum(),ladder_wins=int((delta<0).sum()),interval=np.quantile(delta[ix].sum(1)/nb[ix].sum(1),[.025,.975]).tolist())
    with (a.out/f'seed{a.seed}.json').open('x') as f:json.dump(r,f,indent=2);f.write('\n')
    print(r,flush=True)


if __name__=='__main__':main()
