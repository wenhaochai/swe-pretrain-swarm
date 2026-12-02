"""Pair shifted SwiGLU with the matching seed of the native parallel control."""
import json, sys
from pathlib import Path
import numpy as np

control, trial = map(Path, sys.argv[1:]); results = []
for seed in (0, 1):
    dirs = [control/f'{seed}-parallel', trial/f'{seed}-shifted']
    a, b = [json.loads((p/'stats.json').read_text()) for p in dirs]
    assert all(a[k] == b[k] for k in ('seed', 'updates', 'input_tokens', 'digest'))
    assert a['updates'] == 128 and a['input_tokens'] == 16384
    x, y = [np.array(json.loads((p/'rows.json').read_text())) for p in dirs]
    assert np.array_equal(x[:,:2], y[:,:2]) and x.shape == (24,3)
    nb = x[:,0]; delta = y[:,2]-x[:,2]; assert nb.sum() == 151097 and x[:,1].sum() == 43260
    draw = np.random.default_rng(49).integers(24, size=(5000,24))
    results.append(dict(seed=seed, control=x[:,2].sum()/nb.sum(), shifted=y[:,2].sum()/nb.sum(),
                        delta=delta.sum()/nb.sum(), shifted_wins=int((delta<0).sum()),
                        interval=np.quantile(delta[draw].sum(1)/nb[draw].sum(1), [.025,.975]).tolist()))
with (trial/'results.json').open('x') as f:
    json.dump(results, f, indent=2); f.write('\n')
print(results)
