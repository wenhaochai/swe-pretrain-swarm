"""Complete a 2x2 initialization-by-window design with two fresh paired fits."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open('x') as f:
        json.dump(data, f, indent=2); f.write('\n')
    print(data, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('query', 'agreement', 'out'):
        p.add_argument(name, type=Path)
    a = p.parse_args(); a.out.mkdir(exist_ok=True)
    here = Path(__file__).resolve().parent
    recipes = [here.parent / name / 'recipe' for name in ('native32-late-gate', 'native-agreement-gate')]
    assert (recipes[0]/'train.py').read_bytes() == (recipes[1]/'train.py').read_bytes()
    ref = read(here.parent/'native-agreement-gate/results.json')
    effects = {}; counts = None
    for init, windows in [(0,0), (1,1), (0,1), (1,0)]:
        if init == windows:
            dirs = [a.query/f'{init}-gated', a.agreement/f'{init}-agreement']
        else:
            dirs = [a.out/f'i{init}w{windows}-{arm}' for arm in ('query','agreement')]
            for recipe, dst in zip(recipes, dirs):
                subprocess.run([sys.executable, '-IB', str(here/'train_score.py'), str(recipe), str(init), str(dst), '--windows', str(windows)], check=True)
        digest = read(a.query/f'{windows}-gated/stats.json')['digest']
        assert digest != read(a.query/f'{1-windows}-gated/stats.json')['digest']
        for d in dirs:
            s = read(d/'stats.json'); assert (s['digest'],s['updates'],s['input_tokens'],s['seed']) == (digest,128,16384,init)
        q,g = [np.array(read(d/'rows.json')) for d in dirs]
        if counts is None: counts = q[:,:2]
        assert np.array_equal(q[:,:2],counts) and np.array_equal(g[:,:2],counts)
        nb = counts[:,0]; ix = np.random.default_rng(49).integers(len(nb),size=(5000,len(nb)))
        def estimate(d):
            return dict(delta=d.sum()/nb.sum(), interval=np.quantile(d[ix].sum(1)/nb[ix].sum(1),[.025,.975]).tolist())
        d = g[:,2]-q[:,2]; effects[init,windows] = d
        bpbs = [r[:,2].sum()/nb.sum() for r in (q,g)]
        if init == windows:
            assert bpbs == [ref[init]['bpb'][arm] for arm in ('attention_only','agreement')]
        save(a.out/f'i{init}w{windows}.json', dict(init=init,windows=windows,query_agreement_bpb=bpbs,wins=int((d<0).sum()),**estimate(d)))
    a00,a01,a10,a11 = [effects[key] for key in [(0,0),(0,1),(1,0),(1,1)]]
    save(a.out/'contrasts.json', {k:estimate(v) for k,v in dict(init_1_minus_0=(a10+a11-a00-a01)/2, windows_1_minus_0=(a01+a11-a00-a10)/2, interaction=a11-a01-a10+a00).items()})


if __name__ == '__main__': main()
