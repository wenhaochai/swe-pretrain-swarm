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
PLAN = '58b65b0f8a0725f846bd41c0bf1529a5f75a2c9f1c3e8ebd45440d7bc7e6269f'
WEIGHTS = dict(other_before=.22, other_after=.08, arg_targets=24644,
               other_targets=207458, masked_targets=2938)
INSERT = b"""    other=weight==.22; args=weight==1; masked=weight==0
    weight_audit=dict(other_before=.22,other_after=.08,arg_targets=int(args.sum()),other_targets=int(other.sum()),masked_targets=int(masked.sum()))
    assert (weight_audit['arg_targets'],weight_audit['other_targets'],weight_audit['masked_targets'])==(24644,207458,2938) and (args|other|masked).all()
    weight=weight.masked_fill(other,.08)
    assert torch.equal(weight==.08,other) and torch.equal(weight==1,args) and torch.equal(weight==0,masked)
    atomic(HOME/'weight_check.json',weight_audit)
"""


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
    src = (BASE / 'run.py').read_bytes()
    anchor = b"atomic(HOME/'exposure.json',exposure)\n"
    arm = b"ARMS=('widefit',)\n"
    require(src.count(anchor) == src.count(arm) == 1, 'source anchor')
    expected = src.replace(arm, b"ARMS=('wideweight',)\n").replace(anchor, anchor + INSERT)
    require((HERE / 'run.py').read_bytes() == expected, 'run.py: unexpected source delta')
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


def report(sel, base, new):
    # Resample the same repository indices across both arms, fixed seeds and panels.
    draws = np.random.default_rng(46246).integers(0, 32, size=(10000, 32))
    print('Age 256. Delta = wideweight minus widefit (negative favors wideweight). '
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
                primary = 'PRIMARY ' if (panel, key, ids) == ('whole', 'arg_bits', SEEDS) else ''
                group = 'pooled' if ids == SEEDS else str(ids[0])
                scale = len(ids) * n.sum()
                print(f'{primary}{label} | {group} | widefit {a.sum()/scale:.8f} wideweight {b.sum()/scale:.8f} '
                      f'delta {delta:+.8f} | W/T/L {wtl} | CI [{lo:+.8f}, {hi:+.8f}]')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-only', action='store_true', help='check baseline and candidate source/plan; no new records needed')
    args = parser.parse_args()
    authenticate()
    sel = load(BASE / 'selection.json')
    base = arm_records(BASE, 'widefit', sel)
    sources()
    print('Baseline schedules, counts, scores and 64 ordered shards validated; candidate source delta and plan exact.')
    if args.baseline_only:
        return
    equal(load(HERE / 'selection.json'), {**sel, 'plan': PLAN}, 'selection: split, counts, denominators, cohort or plan')
    require((HERE / 'exposure.json').read_bytes() == (BASE / 'exposure.json').read_bytes(), 'exposure.json not byte-identical')
    equal(load(HERE / 'weight_check.json'), WEIGHTS, 'weight_check.json')
    new = arm_records(HERE, 'wideweight', sel, baseline=base)
    print('Wideweight records verified, including exact initialization parity, zero dev events, exposure and weight audit.')
    report(sel, base, new)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        sys.exit(f'Verification failed: {e}')
