"""Pair fits at the longer horizon, checking earlier crops and held rows."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('short_gate', 'short_conv', 'out'):
        p.add_argument(name, type=Path)
    p.add_argument('--seed', required=True, type=int, choices=(0,1)); a=p.parse_args()
    here=Path(__file__).resolve().parent; a.out.mkdir(exist_ok=True)
    old=[a.short_gate/f'{a.seed}-gated',a.short_conv/f'{a.seed}-gated_kvconv']
    dirs=[a.out/f'{a.seed}-{name}' for name in ('gate','conv')]
    recipes=[here.parent/name/'recipe' for name in ('native32-late-gate','native-gated-kvconv')]
    assert (recipes[0]/'train.py').read_bytes()==(recipes[1]/'train.py').read_bytes()
    for recipe,d in zip(recipes,dirs):
        subprocess.run([sys.executable,'-IB',str(here/'train_score.py'),str(recipe),str(a.seed),str(d)],check=True)
    stats=[read(d/'stats.json') for d in dirs]
    for s,prev in zip(stats,old):
        assert (s['seed'],s['updates'],s['input_tokens'],s['digest'])==(a.seed,384,49152,stats[0]['digest'])
        assert s['prefix']==read(prev/'stats.json')['digest']
    q0,c0,q,c=[np.array(read(d/'rows.json')) for d in old+dirs]
    for r in (c0,q,c): assert np.array_equal(r[:,:2],q0[:,:2])
    nb=q[:,0]; ix=np.random.default_rng(49).integers(len(nb),size=(5000,len(nb)))
    def contrast(d):
        return dict(delta=d.sum()/nb.sum(),interval=np.quantile(d[ix].sum(1)/nb[ix].sum(1),[.025,.975]).tolist())
    d=c[:,2]-q[:,2]; short=c0[:,2]-q0[:,2]
    assert contrast(short)['delta']==read(here.parent/'native-gated-kvconv/results.json')[a.seed]['gated_kvconv_minus']['attention_only']['delta']
    r=dict(seed=a.seed,updates=384,input_tokens=49152,bytes=int(nb.sum()),targets=int(q[:,1].sum()),repos=len(nb),gate_conv_bpb=[x[:,2].sum()/nb.sum() for x in (q,c)],conv_minus_gate=contrast(d),wins=int((d<0).sum()),effect_384_minus_128=contrast(d-short))
    with (a.out/f'seed{a.seed}.json').open('x') as f:json.dump(r,f,indent=2);f.write('\n')
    print(r,flush=True)


if __name__=='__main__': main()
