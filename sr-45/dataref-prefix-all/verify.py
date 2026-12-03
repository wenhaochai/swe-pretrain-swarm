import json
from pathlib import Path
import sys
import numpy as np

mode, old, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); new = out / 'all'; partial = old / 'partial'
if mode == 'fit':
    configs = [json.loads((p/'config.json').read_text()) for p in (partial, new)]
    assert configs[0]['model'] == configs[1]['model']
    assert (partial/'custom_tok.json').read_bytes() == (new/'custom_tok.json').read_bytes()
    for key in ('selection','conj_stats','probe_counts'):
        assert configs[0]['train_summary'][key] == configs[1]['train_summary'][key]
    for c in configs:
        m, = c['train_summary']['members']; assert (m['steps'],m['total_tokens']) == (32,16384)
        assert [(s['T'],s['B'],s['steps']) for s in m['stages']] == [(256,2,32)]
    counts = np.zeros(9, dtype=int); hit = 0
    for i in range(1,33):
        name = f'batch-{i:03d}.npz'
        with np.load(partial/name) as a, np.load(new/name) as b:
            assert a['digest'].item()==b['digest'].item() and np.array_equal(a['sched'],b['sched'])
            av,bv = a['valid'].astype(bool),b['valid'].astype(bool); add = bv & ~av
            assert not (av & ~bv).any() and np.array_equal(a['cat'][av], b['cat'][av])
            counts += np.bincount(b['cat'][add],minlength=9); hit += int(add.any())
    assert counts[6:8].sum()==0 and counts.sum()>0
    print(json.dumps(dict(added_nonargument_labels=int(counts.sum()),by_category=counts.tolist(),affected_updates=hit)))
else:
    assert mode=='panels'
    for name in ('original','transfer'):
        a,b = [json.loads((p/(name+'.json')).read_text()) for p in (old,out)]
        assert b['arms'] == [str(new), *a['arms']] and b['bpb'][1:] == a['bpb']
        for key in ('repos','arg_bytes','panel_sha256') + (('skipped_repos','skipped_panel_sha256') if name=='transfer' else ()):
            assert a[key]==b[key]
        print(name,'native and argument-only BPBs reproduced')
