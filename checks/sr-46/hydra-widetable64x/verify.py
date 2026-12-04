"""Offline, read-only: python -I -B verify.py [--baseline-only]. Never imports fit code."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'hydra-widefit-replay46'
SEEDS = (46211, 46212)
AGES = (0, 32, 96, 256)
BITS = ('arg_bits', 'other_bits')
PANELS = {'original': 14, 'transfer': 32, 'fresh': 32}
# Verified by tracing the local loose commit -> tree -> checks/sr-46/hydra-widefit.
COMMIT = 'e2f5b4b96d093d39266ddc78184ed93d8d139644'
TREE = '258bf48a6852ee857211bfa81120b788f5392a6c'
PLAN = '2dddf99ae0cd9e7aa752c09d84c1f02db4bd68320a4c749f019b2abba72e70f3'
RUN = '36bc6133b04f5f61633f4ed76921e5044d05c73f559d7f8cf880549c55e17896'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def equal(a, b, why):
    def canonical(x):
        return json.dumps(x, sort_keys=True, allow_nan=False)
    require(canonical(a) == canonical(b), why)


def load(path):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), f'{path.name}: duplicate key')
        return obj
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def inventory(arm):
    tags = ['whole', *(f'repo{i}' for i in range(32)), *(f'age{i}' for i in AGES)]
    return {f'{arm}.{s}.{tag}.json' for s in SEEDS for tag in tags}


def authenticate():
    # Reconstruct the published subtree directly; no git executable, object DB,
    # mutable ref, network, or historical script required at verification time.
    def oid(kind, data):
        return hashlib.sha1(f'{kind} {len(data)}\0'.encode() + data).digest()
    names = inventory('widefit') | set(('README.md check.py exposure.json plan.json reconcile.py '
                                        'run.py selection.json surviving_manifest.json verification.txt windows.py').split())
    blobs = {n: oid('blob', (BASE / n).read_bytes()) for n in names}
    # The published README adds a results postscript to the local pre-results README.
    # Accept only those two known versions. README is never an input to a comparison.
    published = bytes.fromhex('8c415e3753156302e52e6fa3dcc39bdfec507157')
    if blobs['README.md'] != published:
        require(blobs['README.md'].hex() == '5748d451cbf66726b7265e6a2c779934e0df5431', 'unrecognized baseline README')
        print('Baseline README is the known pre-results version; the published README adds a postscript.')
        blobs['README.md'] = published
    tree = b''.join(b'100644 ' + n.encode() + b'\0' + blobs[n] for n in sorted(names))
    require(oid('tree', tree).hex() == TREE, 'baseline differs from published tree ' + TREE)
    print(f'Authenticated all {len(names)-1} non-README widefit files: commit {COMMIT}, subtree {TREE}.')


def sources():
    require(hashlib.sha256((HERE / 'run.py').read_bytes()).hexdigest() == RUN, 'run.py changed')
    require((HERE / 'windows.py').read_bytes() == (BASE / 'windows.py').read_bytes(), 'windows.py changed')
    require(hashlib.sha256((HERE / 'plan.json').read_bytes()).hexdigest() == PLAN, 'new plan changed')


def scores(obj, size, label):
    require(set(obj) == set(BITS), label + ' score keys')
    for vals in obj.values():
        require(type(vals) is list and len(vals) == size and
                all(type(x) is float and math.isfinite(x) and x > 0 for x in vals), label + ' bit sums')


def arm_records(d, arm, sel, baseline=None):
    require({p.name for p in d.glob(arm + '.*.json')} == inventory(arm), arm + ' age/shard/seal inventory')
    records = {}
    for s, cpu in zip(SEEDS, (27, 28)):
        schedule = np.random.default_rng(s).integers(0, 1469, size=(256, 2)).astype('<i8')
        digest = hashlib.sha256(schedule.tobytes()).hexdigest()
        for age in AGES:
            tag = f'{arm}.{s}.age{age}.json'
            rec = load(d / tag)
            panels = rec.pop('scores')
            equal(rec, dict(seed=s, cpu=cpu, arm=arm, counts=sel['counts'], age=age,
                            schedule=digest, dev_events=0), tag + ' metadata')
            require(set(panels) == (set(PANELS) if age == 256 else {'original', 'transfer'}), tag + ' panels')
            for panel, value in panels.items():
                scores(value, PANELS[panel], tag + ' ' + panel)
                records[s, age, panel] = value
                if baseline is not None and age == 0:
                    equal(value, baseline[s, age, panel], tag + ' ' + panel + ' initialization')
        tag = f'{arm}.{s}.whole.json'
        rec = load(d / tag)
        seal = rec.pop('scores')
        equal(rec, dict(seed=s, arm=arm, age=256, dev_events=0, den=sel['whole_den']), tag + ' metadata')
        scores(seal, 32, tag)
        for i in range(32):
            shard = f'{arm}.{s}.repo{i}.json'
            equal(load(d / shard), dict(seed=s, arm=arm, i=i, scores={k: seal[k][i] for k in BITS}), shard)
        records[s, 256, 'whole'] = seal
    return records


def report(sel, base, new, ref):
    # Resample the same repository indices across both arms, fixed seeds and panels.
    draws = np.random.default_rng(46246).integers(0, 32, size=(10000, 32))
    print(f'Age 256. Delta = widetable64x minus {ref} (negative favors widetable64x). '
          '95% paired repository percentile CI, 10,000 common draws, RNG 46246, seeds fixed.')
    for panel in ('whole', 'fresh'):
        for key, denkey, col, unit in [('arg_bits', 'arg_bytes', 0, 'argument BPB'),
                                       ('other_bits', 'other_targets', 2, 'other BPT')]:
            n = np.array(sel['whole_den'][denkey] if panel == 'whole' else [row[col] for row in sel['counts'][panel]])
            label = ('whole-session' if panel == 'whole' else 'same-session crop') + ' ' + unit
            for ids in (SEEDS, (SEEDS[0],), (SEEDS[1],)):
                a, b = (np.array([records[s, 256, panel][key] for s in ids]) for records in (base, new))
                d = (b - a).mean(axis=0)
                delta = d.sum() / n.sum()
                lo, hi = np.quantile(d[draws].sum(axis=1) / n[draws].sum(axis=1), [.025, .975])
                wtl = '/'.join(str(np.count_nonzero(x)) for x in (d < 0, d == 0, d > 0))
                primary = ('PRIMARY ' if ref=='widetable16x' else 'SECONDARY ') if (panel, key, ids) == ('whole', 'arg_bits', SEEDS) else ''
                group = 'pooled' if ids == SEEDS else str(ids[0])
                scale = len(ids) * n.sum()
                print(f'{primary}{label} | {group} | {ref} {a.sum()/scale:.8f} widetable64x {b.sum()/scale:.8f} '
                      f'delta {delta:+.8f} | W/T/L {wtl} | CI [{lo:+.8f}, {hi:+.8f}]')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-only', action='store_true', help='check baseline and candidate source/plan; no new records needed')
    args = parser.parse_args()
    authenticate()
    sel = load(BASE / 'selection.json')
    base = arm_records(BASE, 'widefit', sel)
    unit = HERE.parent / 'hydra-wideunit46'
    names=inventory('wideunit') | set('exposure.json plan.json rate.46211.json rate.46212.json run.py selection.json verification.txt verify.py windows.py'.split())
    def oid(kind,data):return hashlib.sha1(f'{kind} {len(data)}\0'.encode()+data).digest()
    tree=b''.join(b'100644 '+n.encode()+b'\0'+oid('blob',(unit/n).read_bytes()) for n in sorted(names))
    require(oid('tree',tree).hex()=='667d7ff1fb7f93c92b6f24b62d866ffcff3158fe','unit tree mismatch')
    unitsel=load(unit/'selection.json');equal(unitsel,{**sel,'plan':hashlib.sha256((unit/'plan.json').read_bytes()).hexdigest()},'unit cohort');unitruns=arm_records(unit,'wideunit',unitsel,baseline=base)
    t4 = HERE.parent / 'hydra-widetable4x46'
    names4=inventory('widetable4x') | set('exposure.json plan.json tables.46211.json tables.46212.json run.py selection.json verification.txt verify.py windows.py'.split())
    def oid(kind,data):return hashlib.sha1(f'{kind} {len(data)}\0'.encode()+data).digest()
    tree4=b''.join(b'100644 '+n.encode()+b'\0'+oid('blob',(t4/n).read_bytes()) for n in sorted(names4))
    require(oid('tree',tree4).hex()=='c2d3887e15d8c5add7f16a09b487af049882aee0','widetable4x tree mismatch')
    t4sel=load(t4/'selection.json');equal(t4sel,{**sel,'plan':hashlib.sha256((t4/'plan.json').read_bytes()).hexdigest()},'widetable4x cohort');t4runs=arm_records(t4,'widetable4x',t4sel,baseline=base)
    t16 = HERE.parent / 'hydra-widetable16x46'
    names16=inventory('widetable16x') | set('exposure.json plan.json tables.46211.json tables.46212.json run.py selection.json verification.txt verify.py windows.py'.split())
    tree16=b''.join(b'100644 '+n.encode()+b'\0'+oid('blob',(t16/n).read_bytes()) for n in sorted(names16))
    require(oid('tree',tree16).hex()=='054d1b6b2b177af1f691185b915eb8ff43f2d3f0','widetable16x tree mismatch')
    t16sel=load(t16/'selection.json');equal(t16sel,{**sel,'plan':hashlib.sha256((t16/'plan.json').read_bytes()).hexdigest()},'widetable16x cohort');t16runs=arm_records(t16,'widetable16x',t16sel,baseline=base)
    sources()
    print('Baseline schedules, counts, scores and 64 ordered shards validated; candidate source delta and plan exact.')
    if args.baseline_only:
        return
    equal(load(HERE / 'selection.json'), {**sel, 'plan': PLAN}, 'selection: split, counts, denominators, cohort or plan')
    require((HERE / 'exposure.json').read_bytes() == (BASE / 'exposure.json').read_bytes(), 'exposure.json not byte-identical')
    for seed in SEEDS:
        v=load(HERE/f'tables.{seed}.json')
        equal([v['seed'],v['table_count'],v['table_lr'],v['table_wd'],v['shrinkage'],v['projection_lr'],v['table_grad_steps']],
              [seed,4,.128,.00015625,2e-5,.002,255],'table 64x optimizer audit')
        td=v['table_disp']
        require(set(td)=={'0','1','32','96','256'} and td['0']==0. and all(math.isfinite(x) and x>0 for k,x in td.items() if k!='0'),'table displacement audit')
        require(math.isfinite(v['projection_norm']) and v['projection_norm']>0,'projection norm')
        print('Table 64x rate audit:',v)
    new=arm_records(HERE,'widetable64x',sel,baseline=base)
    report(sel,t16runs,new,'widetable16x')
    report(sel,t4runs,new,'widetable4x')



if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        sys.exit(f'Verification failed: {e}')
