"""Verify equal token streams and count the changed labels actually consumed."""
import json
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1]); arms = [root / a for a in ('control', 'partial')]
cfg = [json.loads((a / 'config.json').read_text()) for a in arms]
assert cfg[0]['model'] == cfg[1]['model']
assert (arms[0]/'custom_tok.json').read_bytes() == (arms[1]/'custom_tok.json').read_bytes()
for key in ('selection', 'probe_counts', 'conj_stats'):
    assert cfg[0]['train_summary'][key] == cfg[1]['train_summary'][key]
for c in cfg:
    m, = c['train_summary']['members']; assert (m['steps'],m['total_tokens']) == (32, 16384)
    assert [(s['T'],s['B'],s['steps']) for s in m['stages']] == [(256,2,32)]
native = added = hit = 0
for step in range(1,33):
    with np.load(arms[0]/f'batch-{step:03d}.npz') as a, np.load(arms[1]/f'batch-{step:03d}.npz') as b:
        assert a['digest'].item() == b['digest'].item() and np.array_equal(a['sched'], b['sched'])
        av, bv = a['valid'].astype(bool), b['valid'].astype(bool)
        new = bv & ~av; assert not (av & ~bv).any()
        assert np.array_equal(a['cat'][av], b['cat'][av]) and np.isin(b['cat'][new], (6,7)).all()
        native += int(np.isin(a['cat'][av], (6,7)).sum()); added += int(new.sum()); hit += int(new.any())
print(json.dumps(dict(updates=32,native_argument_targets=native,added_argument_targets=added,affected_updates=hit)))
