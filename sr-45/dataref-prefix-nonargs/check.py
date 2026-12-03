from pathlib import Path
import sys
import json
import numpy as np

mode, old, full, out = sys.argv[1], *map(Path, sys.argv[2:]); dirs = [old/'control',old/'partial',out/'nonargs',full/'all']
if mode == 'fit':
    cfg = [json.loads((d/'config.json').read_text()) for d in dirs]; counts = np.zeros(9, dtype=int)
    for d,c in zip(dirs,cfg):
        assert c['model'] == cfg[0]['model'] and (d/'custom_tok.json').read_bytes() == (dirs[0]/'custom_tok.json').read_bytes()
        for k in ('selection','conj_stats','probe_counts'): assert c['train_summary'][k] == cfg[0]['train_summary'][k]
        m, = c['train_summary']['members']; assert (m['steps'],m['total_tokens']) == (32,16384)
        assert [(s['T'],s['B'],s['steps']) for s in m['stages']] == [(256,2,32)]
    for i in range(1,33):
        batches = []
        for d in dirs:
            with np.load(d/f'batch-{i:03d}.npz') as z: batches.append(dict(z))
        n,a,x,f = [z['valid'].astype(bool) for z in batches]
        assert np.array_equal(a & x,n) and np.array_equal(a | x,f)
        for b in batches:
            v = b['valid'].astype(bool)
            assert np.array_equal(b['cat'][v],batches[-1]['cat'][v])
            assert np.array_equal(b['sched'],batches[0]['sched']) and b['digest'].item()==batches[0]['digest'].item()
        counts += np.bincount(batches[2]['cat'][x & ~n],minlength=9)
    assert counts.tolist() == json.loads((full/'exposure.json').read_text())['by_category']
    print('Masks exactly factorize on all consumed steps:', counts.tolist())
else:
    assert mode == 'panels'
    for panel in ('original','transfer'):
        a,b = [json.loads((p/(panel+'.json')).read_text()) for p in (out,full)]
        assert a['arms']==list(map(str,dirs)) and [a['bpb'][i] for i in (3,0,1)]==b['bpb']
        for k in ('repos','arg_bytes','panel_sha256') + (('skipped_panel_sha256','skipped_repos') if panel=='transfer' else ()): assert a[k]==b[k]
        print(panel, 'three frozen BPBs reproduced; interaction:', a['interaction'])
