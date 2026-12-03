"""Verify anonymous score sums against authenticated historical records; no training."""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WS = Path('/workspace')
SEEDS = (46211, 46212)
ARMS = ('gainlr', 'standard')
REFS = {
    'gainlr': ('hydra-gainlr46', 'gainlr', (
        'd2e14ea9cf8df1b06bee889a133da375fc1f3ed643ff054578482e6ce69d1512',
        '1f42ca0f8232dfa9cf18ca44ea93bcd7666163aac83e169e80628ed09d0fd2a4')),
    'standard': ('hydra-headradius46', 'full', (
        'be4374cdfb967e4d6dc60d4b7dfab5f8a77e874a615fdc8b3f90fee197a7ba35',
        '64963b4768b75e4c44f7947deada2720ad13e7a4d4ec7ca49c640df1d1b2664d')),
}
# Each triple is literal argument bytes, shifted argument targets, shifted other targets.
HIST = {'original': (14, (3924, 1562, 12746)), 'transfer': (32, (7962, 3002, 29702))}
BUCKETS = {'arg_bits': ('arg_BPB', 0), 'other_bits': ('other_BPT', 2)}
BOOT_SEED = 46246
DRAWS = 10000


def read(path, pin=None):
    data = path.read_bytes()
    if pin is not None:
        assert hashlib.sha256(data).hexdigest() == pin, f'bad SHA-256: {path}'
    def unique(items):
        obj = dict(items)
        assert len(items) == len(obj), f'duplicate JSON key in {path}'
        return obj
    return json.loads(data, object_pairs_hook=unique)


def valid_counts(rows, n):
    assert len(rows) == n and all(len(r) == 3 and all(type(v) is int and v > 0 for v in r) for r in rows)


def valid_scores(scores, n):
    assert set(scores) == BUCKETS.keys()
    for vals in scores.values():
        assert len(vals) == n and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in vals)


def historical(seed, arm):
    folder, tag, pins = REFS[arm]
    ref = read(WS / folder / f'{seed}.json', pins[SEEDS.index(seed)])
    assert ref['seed'] == seed and ref['dev_events'] == 0
    for name, (n, totals) in HIST.items():
        rows = ref['counts'][name]
        valid_counts(rows, n)
        assert tuple(map(sum, zip(*rows))) == totals
    return ref, ref['arms'][tag]


def wtl(d):
    return '/'.join(str(np.count_nonzero(test)) for test in (d < 0, d == 0, d > 0))


def report(panel, age, cells, rows):
    """Cells keyed by (seed, arm), each containing both buckets in identical repo order."""
    n = len(rows)
    draws = np.random.default_rng(BOOT_SEED).integers(n, size=(DRAWS, n))
    for bucket, (unit, column) in BUCKETS.items():
        den = np.asarray([r[column] for r in rows], dtype=np.int64)
        bits = np.array([[cells[seed, arm][bucket] for arm in ARMS] for seed in SEEDS])
        # Keep seeds fixed and paired, collapsing their bit differences within each repo.
        delta = bits[:, 0] - bits[:, 1]
        for seed, d, by_arm in zip(SEEDS, delta, bits, strict=True):
            rates = by_arm.sum(axis=1) / den.sum()
            print(f'{panel} age={age} {unit} seed={seed} gainLR={rates[0]:.9f} standard={rates[1]:.9f} delta={d.sum()/den.sum():+.9f} W/T/L={wtl(d)}')
        rates = bits.sum(axis=(0, 2)) / (len(SEEDS) * den.sum())
        repo_delta = delta.mean(axis=0)
        pooled = repo_delta.sum() / den.sum()
        boot = repo_delta[draws].sum(axis=1) / den[draws].sum(axis=1)
        lo, hi = np.quantile(boot, [.025, .975])
        print(f'{panel} age={age} {unit} pooled gainLR={rates[0]:.9f} standard={rates[1]:.9f} delta={pooled:+.9f} W/T/L={wtl(repo_delta)} paired_repo_95%=[{lo:+.9f},{hi:+.9f}]')


AGES = (0, 32, 96, 256)
CPUS = {'standard': (27, 28), 'gainlr': (34, 35)}
CROP_REF = 'c076d2d490b873e6da2a4899852f18d5c9fd85627034e9019aba066c46d5d8c6'


def selection():
    selected = read(HERE/'selection.json', '215522d24cc777a5b5bab1fd5c3d26b2d9f8071f142e9de027a82d1049391584')
    old = read(WS/'hydra-gatecrop46/46211.json', CROP_REF)
    assert selected['plan'] == hashlib.sha256((HERE/'plan.json').read_bytes()).hexdigest()
    assert selected['cohort'] == hashlib.sha256((HERE/'cohort.py').read_bytes()).hexdigest()
    counts, audit = selected['counts'], selected['audit']
    assert counts.keys() == {*HIST, 'fresh'}
    expected, _ = historical(SEEDS[0], 'standard')
    assert all(counts[k] == expected['counts'][k] for k in HIST)
    assert audit['selection'] == old['selection']
    assert (audit['head_fit_repos'], audit['head_original_repos'], audit['head_old_transfer_repos'], audit['fresh_distinct_crops']) == (152, 166, 32, 32)
    assert audit['head_distinct_crops'] > 0
    keys = {'fit_repo', 'original_repo', 'old_transfer_repo', 'original_alias', 'old_transfer_alias', 'original_text', 'old_transfer_text', 'loaded_cropped_text'}
    assert audit['overlaps'] == dict.fromkeys(keys, 0)
    fresh = counts['fresh']
    valid_counts(fresh, 32)
    # Pin actual loss-blind HEAD counts, not counts substituted from another run.
    # Independent cross-check: the previously audited gatecrop triples in this
    # order have the same digest, not merely the same three column totals.
    canonical = json.dumps(fresh, separators=(',', ':')).encode()
    assert hashlib.sha256(canonical).hexdigest() == '57c40a70f632f5c4098f40a4d0a97aab92ec459882d17c95c00be93dcf8d85d4'
    assert old['kept'] == list(range(32))
    den = old['denominators']
    assert fresh == list(map(list, zip(*(den[k] for k in ('arg_bytes', 'arg_targets', 'other_targets')), strict=True))), 'fresh vs archived gatecrop per-repo denominator mismatch'
    assert all(a + o <= 1022 for _, a, o in fresh)
    return fresh


def verify(fresh):
    """Require both arms and seeds at every age before emitting any performance results."""
    valid_counts(fresh, 32)
    panels = {}
    scores = {}
    matched = 0
    for j, seed in enumerate(SEEDS):
        for arm in ARMS:
            ref, trace = historical(seed, arm)
            expected = {**ref['counts'], 'fresh': fresh}
            assert set(expected) == {*HIST, 'fresh'}
            for name, rows in expected.items():
                assert panels.setdefault(name, rows) == rows
            for age in AGES:
                path = HERE / f'{arm}.{seed}.age{age}.json'
                snap = read(path)
                assert (snap['arm'], snap['seed'], snap['cpu'], snap['age']) == (arm, seed, CPUS[arm][j], age), path
                assert snap['schedule'] == ref['schedule'] and snap['dev_events'] == 0, path
                assert snap['counts'] == expected, f'denominator mismatch: {path}'
                available = expected.keys() if age == 256 else HIST.keys()
                assert snap['scores'].keys() == available, path
                for name, cell in snap['scores'].items():
                    valid_scores(cell, len(expected[name]))
                    if name in HIST:
                        assert cell == trace[str(age)]['scores'][name], f'historical bit sums differ: {path} {name}'
                        matched += sum(map(len, cell.values()))
                    scores.setdefault((name, age), {})[seed, arm] = cell
    assert matched == 1472
    return panels, scores, matched


def main():
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode or sys.flags.optimize:
        raise SystemExit('run python3 -IB check.py; do not disable assertions')
    if sys.argv[1:] not in ([], ['--selection-only']):
        raise SystemExit('usage: python3 -IB check.py [--selection-only]')
    fresh = selection()
    if sys.argv[1:]:
        print('PASS fresh selection and denominators (repos, literal arg bytes, shifted arg targets, shifted other targets):', len(fresh), *map(sum, zip(*fresh)))
        return
    panels, scores, matched = verify(fresh)
    print(f'PASS: {matched} exact historical per-repo bit sums (2 arms x 2 seeds x 4 ages x 46 repositories x 2 buckets).')
    print('Denominators per seed, per arm (repositories, literal argument bytes, shifted argument targets, shifted non-EOS other targets):')
    for name, rows in panels.items():
        print(name, len(rows), *map(sum, zip(*rows)))
    old = read(WS/'hydra-gatecrop46/46211.json', CROP_REF)['denominators']
    print('reference_gatecrop (historical comparison only)', len(old['arg_bytes']), *(sum(old[k]) for k in ('arg_bytes','arg_targets','other_targets')))
    print(f'All deltas = gainLR minus standard (negative favors gainLR). Exact-bit repo W/T/L; pooled ratios of sums. Percentile CIs resample paired repositories with replacement ({DRAWS} draws, RNG seed {BOOT_SEED}); both model seeds held fixed, not independent repository replicates.')
    report('fresh', 256, scores['fresh', 256], fresh)
    for name in HIST:
        for age in AGES:
            report(name, age, scores[name, age], panels[name])


if __name__ == '__main__':
    try:
        main()
    except FileNotFoundError as exc:
        raise SystemExit(f'incomplete verification: missing {exc.filename}') from None
