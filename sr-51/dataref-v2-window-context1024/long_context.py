"""Paired v2 TRAIN screen with the reference progression ending at T1024."""
from pathlib import Path
import runpy, sys
import numpy as np

base = Path(__file__).resolve().parents[1]
parent = base / 'dataref-v2-depth12-newpanel' / 'repeat.py'
sys.path.insert(0, str(parent.parent))
import repeat as R
D, S = R.D, R.S
prior = Path('/tmp/sr51-v2-depth12-newpanel-v1')
assert S.sha(parent) == '563fa46b9e01e4f3028d69fd9eda905229413117e2c0b93d2815e03380102e07'

if __name__ == '__main__':
    cmd, out = sys.argv[1], Path(sys.argv[2]).resolve()
    D.V.verify()
    if cmd == 'prepare':
        runpy.run_path(str(parent), run_name='__main__')
    elif cmd in ('fit', 'pair'):
        seed = int(sys.argv[3]); assert seed in S.seeds
        assert S.load(out/'panel.json') == S.load(prior/'panel.json')
        S.data = R.ref/'data'; S.sources.update(D.V.arms)
        if cmd == 'fit':
            arm = sys.argv[4]; assert arm in S.arms
            fit = D.C.variant(S.fit, [('--seq_len 256 --batch 2', '--seq_len 1024 --batch 1'), ('--layers 6 ', ''), ('--loop_end 3 ', ''), ("m['total_tokens']==65536", "m['total_tokens']==131072")])
            fit(out, seed, arm)
            d = out/f'{seed}-{arm}'; c = S.load(d/'config.json'); m = c['model']
            assert (m['layers'], m['loop_end'], m['loop_num_passes'], m['hidden'], m['seq_len'], m['full_attn_every'], m['full_attn_offset']) == (12,12,1,64,1024,6,3)
            stages = c['train_summary']['members'][0]['stages']
            assert [(v['T'], v['B']) for v in stages] == [(512,2),(1024,1),(1024,1)] and all(v['steps'] > 0 for v in stages)
            assert S.sha(d/'custom_tok.json') == S.sha(prior/d.name/'custom_tok.json')
            (d/'validated').touch(exist_ok=False)
        else:
            assert all((out/f'{seed}-{a}'/'validated').is_file() for a in S.arms)
            pair = D.C.variant(S.pair, [('context==256','context==1024'), ('plan(len(ids),256','plan(len(ids),1024')]); pair(out, seed)
            name = f'pair{seed}.json'; assert np.array_equal(np.array(S.load(out/name))[:,:3], np.array(S.load(prior/name))[:,:3]); (out/f'checked{seed}').touch(exist_ok=False)
    elif cmd == 'report':
        assert all((out/f'checked{s}').is_file() for s in S.seeds); S.report(out)
    else:
        raise ValueError(cmd)
