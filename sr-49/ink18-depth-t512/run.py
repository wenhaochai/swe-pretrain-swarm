"""CPU only. Run with python -IB run.py; persist only verified measurements."""
from pathlib import Path
import importlib.util
import json
import multiprocessing as mp
from statistics import fmean

HERE = Path(__file__).resolve().parent


def load_module(folder, name):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / folder / 'run.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


d = load_module('ink18-depth-ceiling', 'depth_trial')
n = load_module('ink1p-native-transfer-t512', 'native_windows')
manifest = d.load(n.MANIFEST)
arms = ('full', 'progressive', 'equal_data')
metrics = ('equal_repo', 'pooled_byte')


def fold(seed):
    ds, _, panel, info = n.prepare(seed)
    frozen = manifest['folds'][str(seed)]
    assert info == {k:v for k,v in frozen.items() if k != 'expected'}
    assert ds['train_ids'].shape[1] == 512
    order = (arms, arms[1:]+arms[:1], arms[2:]+arms[:2], arms[::-1])[d.SEEDS.index(seed)]
    rows = {}
    for arm in order:
        dest = HERE/'rows'/f'{seed}-{arm}.json'
        if not dest.exists():
            row = d.trial(ds, panel, info, arm, context=512)
            tmp = dest.with_suffix('.tmp'); tmp.write_text(json.dumps(row, indent=2)+'\n'); tmp.rename(dest)
        r = rows[arm] = d.load(dest)
        assert (r['seed'],r['arm'],r['panel']) == (seed,arm,info['panel_sha256'])
        assert r['tokens']==r['steps']*6*512 and r['causal_check'] and r['stateless_check']
        if arm=='full':
            for k in ('arg_targets', 'eligible_targets'):
                assert r[k]==frozen['expected']['native'][k]
        print(seed,arm,r['bpb'],flush=True)
    f,p,e = (rows[a] for a in arms)
    assert all(f[k]==p[k]==e[k] for k in ('initial','first110','panel'))
    assert all(p[k]==e[k] for k in ('stream','tokens','arg_targets','eligible_targets','steps','unique'))
    assert f['visits']==p['visits']==1980 and f['global_visits']==p['global_visits']==330
    assert e['visits']==2196 and e['global_visits']==366
    return {a:{k:p['bpb'][k]-rows[a]['bpb'][k] for k in metrics} for a in ('full','equal_data')}


def main():
    assert __debug__
    (HERE/'rows').mkdir(exist_ok=True)
    n.ORIG = n.stage.load_repo_grouped_sessions(96,3)
    n.FRESH,audit = n.prior.select(n.ORIG)  # Fit/verify existing manifest; never sample the fresh pool.
    assert audit == manifest['fresh_audit'] and n.hashof(*n.FRESH)==manifest['fresh_order_sha256']
    with mp.get_context('fork').Pool(2, initializer=n.threads, maxtasksperchild=1) as pool:
        paired = dict(zip(d.SEEDS, pool.map(fold,d.SEEDS,chunksize=1)))
    means = {a:{k:fmean(v[a][k] for v in paired.values()) for k in metrics} for a in ('full','equal_data')}
    retention = all(v['full']['equal_repo']<0 for v in paired.values()) and means['full']['pooled_byte']<=0
    (HERE/'results.json').write_text(json.dumps(dict(paired=paired,means=means,retain=retention),indent=2)+'\n')


if __name__=='__main__': main()
