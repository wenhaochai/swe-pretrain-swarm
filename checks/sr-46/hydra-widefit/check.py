"""Read-only verifier. Run with python -I -B check.py [--archive-only]."""
import argparse
import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent
OLD = D.parent / 'hydra-gainwhole46'
SEEDS = (46211, 46212)
AGES = (0, 32, 96, 256)
REPOS = 32
KEYS = ('arg_bits', 'other_bits')
ARCHIVE = '8e0aab16c0c4791d1f2e5b590bf3a1611f8bfabdf67946039dfc9ae12e596ef7'


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def equal(obj, expected, label):
    # Distinguish integer IDs/counts from true/false and floats.
    require(json.dumps(obj, sort_keys=True, allow_nan=False) ==
            json.dumps(expected, sort_keys=True, allow_nan=False), label)


def files(arm):
    for seed in SEEDS:
        tags = [*(f'age{x}' for x in AGES), *(f'repo{i}' for i in range(REPOS)), 'whole']
        for tag in tags:
            yield f'{arm}.{seed}.{tag}.json'


def verify_archive():
    names = ['check.py', 'run.py', 'cohort.py', 'composition.py', 'selection.json',
             'plan.json', 'verification.txt', *files('standard'), *files('gainlr')]
    h = hashlib.sha256()
    for name in sorted(names):
        h.update(name.encode() + b'\0' + hashlib.sha256((OLD / name).read_bytes()).digest())
    require(h.hexdigest() == ARCHIVE, 'archive SHA-256 manifest mismatch')
    # Only run the already fingerprinted read-only historical checker; it checks
    # the earlier crop/reference files too. Never import or execute fit code.
    replay = subprocess.check_output([sys.executable, '-I', '-B', str(OLD / 'check.py')], cwd='/')
    require(replay == (OLD / 'verification.txt').read_bytes(), 'historical verifier transcript changed')
    print(f'Archive verified: {len(names)} pinned files, SHA-256 {ARCHIVE}; historical checker transcript exact.')


def score_shape(score, n, where):
    require(type(score) is dict and set(score) == set(KEYS), where)
    for key, values in score.items():
        require(type(values) is list and len(values) == n and
                all(type(v) is float and math.isfinite(v) and v > 0 for v in values), (where, key))


def verify_outputs():
    for name, digest in [('run.py','e57316672f0ab091d604a617b9e11f19b64f5b76d444e46db58a028cc38b27a8'), ('windows.py','1f0068d419bc28a46dbe8f0c44ebce4475e21bc45d5b6792dd0f5e4598178500')]:
        require(sha(D/name) == digest, name + ' changed')
    require(sha(D / 'plan.json') == '0d08f12d497861456218761ca6d552b98224866f6be7ab29ff7a519d1bab7d3c', 'widefit plan changed')
    sel = read(D / 'selection.json')
    expected = read(OLD / 'selection.json')
    equal(sel, {**expected, 'plan': sha(D / 'plan.json'), 'cohort': sha(OLD / 'cohort.py')}, 'selection')
    names = set(files('widefit'))
    require({p.name for p in D.glob('widefit.*.json')} == names, 'widefit file inventory: missing or extra seed, age or repo')
    records = {}
    for s in SEEDS:
        for age in AGES:
            tag = f'{s}.age{age}.json'
            ref = read(OLD / f'standard.{tag}')
            cur = read(D / f'widefit.{tag}')
            require(set(cur) == set(ref), tag + ' keys')
            equal({k: v for k, v in cur.items() if k != 'scores'},
                  {**{k: v for k, v in ref.items() if k != 'scores'}, 'arm': 'widefit'}, tag + ' metadata')
            equal(cur['counts'], sel['counts'], tag + ' counts')
            require(set(cur['scores']) == set(ref['scores']), tag + ' score panels')
            for panel, score in cur['scores'].items():
                score_shape(score, len(sel['counts'][panel]), tag + ' ' + panel)
            if age == 0:
                equal(cur['scores'], ref['scores'], tag + ' initialization parity')
            for panel in cur['scores']:
                records[s, age, panel] = (ref['scores'][panel], cur['scores'][panel])
        tag = f'{s}.whole.json'
        ref = read(OLD / f'standard.{tag}')
        cur = read(D / f'widefit.{tag}')
        require(set(cur) == set(ref), tag + ' keys')
        equal({k: v for k, v in cur.items() if k != 'scores'},
              {**{k: v for k, v in ref.items() if k != 'scores'}, 'arm': 'widefit'}, tag + ' metadata')
        equal(cur['den'], sel['whole_den'], tag + ' denominators')
        score_shape(cur['scores'], REPOS, tag)
        for i in range(REPOS):
            repo = read(D / f'widefit.{s}.repo{i}.json')
            equal(repo, dict(i=i, arm='widefit', seed=s, scores={k: cur['scores'][k][i] for k in KEYS}),
                  f'seed {s} repo {i} identity/bits')
        records[s, 256, 'whole'] = (ref['scores'], cur['scores'])
    return sel, records


def verify_exposure():
    exp = read(D / 'exposure.json')
    groups = ('population', *(str(s) for s in SEEDS))
    integers = {'eligible_starts', 'wide_zero_arg_ranges', 'identical_slot_ranges',
                'selected_fit_sessions', 'zero_quota_fit_sessions',
                'fit_vs_original_transfer_alias_and_fulltext_overlaps'}
    require(set(exp) == set(groups) | integers, 'exposure keys')
    require(all(type(exp[k]) is int and exp[k] >= 0 for k in integers), 'exposure totals')
    require(exp['eligible_starts'] >= 1469 and exp['wide_zero_arg_ranges'] <= 1469 and
            exp['identical_slot_ranges'] <= 1469 and exp['fit_vs_original_transfer_alias_and_fulltext_overlaps'] == 0,
            'exposure slot / leakage totals')
    ints = {'draws', 'unique_ranges', 'sessions', 'repos', 'arg_targets', 'supervised_targets',
            'ranges_not_inside_original_crop', 'unique_render_chars', 'summed_session_extent_chars'}
    for group in groups:
        if group == 'population':
            draws = unique_ranges = 1469
        else:
            slots = np.random.default_rng(int(group)).integers(0, 1469, size=(256, 2))
            draws, unique_ranges = slots.size, len(np.unique(slots))
            seed_record = read(OLD / f'standard.{group}.age0.json')
            require(hashlib.sha256(slots.astype('<i8').tobytes()).hexdigest() == seed_record['schedule'], 'schedule reconstruction')
        pair = exp[group]
        require(set(pair) == {'standard', 'widefit'}, group + ' exposure arms')
        for arm, r in pair.items():
            require(set(r) == ints | {'arg_fraction', 'mean_normalized_char_start'}, group + ' exposure fields')
            require(all(type(r[k]) is int and r[k] >= 0 for k in ints), group + ' exposure counts')
            require((r['draws'], r['unique_ranges'], r['supervised_targets']) == (draws, unique_ranges, 158*draws),
                    group + ' draw / unique range / supervised budget')
            require(0 < r['repos'] <= r['sessions'] <= unique_ranges and r['arg_targets'] <= r['supervised_targets'] and
                    r['ranges_not_inside_original_crop'] <= draws and 0 < r['unique_render_chars'] <= r['summed_session_extent_chars'],
                    group + ' exposure bounds')
            equal(r['arg_fraction'], r['arg_targets'] / r['supervised_targets'], group + ' argument fraction')
            require(type(r['mean_normalized_char_start']) is float and 0 <= r['mean_normalized_char_start'] < 1,
                    group + ' average start')
            if arm == 'standard':
                require(r['ranges_not_inside_original_crop'] == 0 and r['arg_targets'] >= draws, group + ' historical crop')
            if group != 'population':
                require(all(r[k] <= exp['population'][arm][k] for k in ('repos','sessions','unique_render_chars','summed_session_extent_chars')), group + ' sampled footprint')
        equal([pair['standard'][k] for k in ('repos','sessions')], [pair['widefit'][k] for k in ('repos','sessions')], group + ' matched identities (counts)')
    p = exp['population']; w = p['widefit']; z = exp['wide_zero_arg_ranges']
    require(p['standard']['arg_targets'] == 64839 and w['repos'] == 152 and
            w['sessions'] == exp['selected_fit_sessions'] - exp['zero_quota_fit_sessions'] and
            (1469-z) <= w['arg_targets'] <= 158*(1469-z) and w['ranges_not_inside_original_crop'] <= 1469-exp['identical_slot_ranges'],
            'population historical baseline or widefit slot totals')
    print('Fit exposure (population and actual sampled slots; range counts include repeated draws where applicable):')
    print(json.dumps(exp, sort_keys=True, allow_nan=False))


def interval(values):
    return '[%+.8f, %+.8f]' % tuple(np.quantile(values, [.025, .975]))


def report(sel, records):
    # Resample repo indices jointly across arms and fixed seeds; aggregate bits
    # and denominators before dividing. Use the same draws for crop and whole.
    draws = {n: np.random.default_rng(46246).integers(0, n, size=(10000, n)) for n in (14, 32)}
    print('Age 256; delta = widefit minus standard (negative favors widefit). CIs: paired repository percentile 95%, 10000 draws, RNG seed 46246; conditional on fixed fit seeds.')
    for key, den_key, col, unit in [('arg_bits', 'arg_bytes', 0, 'raw argument BPB'),
                                     ('other_bits', 'other_targets', 2, 'other non-EOS BPT')]:
        pooled = {}
        for panel in ('whole', 'fresh', 'original', 'transfer'):
            n = np.array(sel['whole_den'][den_key] if panel == 'whole' else
                         [row[col] for row in sel['counts'][panel]])
            take = draws[len(n)]
            for seeds in ((SEEDS[0],), (SEEDS[1],), SEEDS):
                bits = np.array([[a[key] for a in records[s, 256, panel]] for s in seeds])
                std, wide = bits.sum(axis=(0, 2)) / (len(seeds) * n.sum())
                d = (bits[:, 1] - bits[:, 0]).mean(axis=0)
                delta = d.sum() / n.sum()
                boot = d[take].sum(axis=1) / n[take].sum(axis=1)
                wtl = '/'.join(str(np.count_nonzero(test)) for test in (d < 0, d == 0, d > 0))
                label = 'same-session crop' if panel == 'fresh' else panel
                print(f'{label} | {unit} | {seeds} | standard {std:.8f} widefit {wide:.8f} delta {delta:+.8f} W/T/L {wtl} CI {interval(boot)}')
                if panel == 'whole' and key == 'arg_bits':
                    print('  anonymous repo BPB deltas, indices 0..31:', ' '.join(f'{v:+.8f}' for v in d / n))
                if seeds == SEEDS:
                    pooled[panel] = (delta, boot)
        w, wb = pooled['whole']; c, cb = pooled['fresh']
        print(f'whole minus same-session crop contrast | {unit} | pooled delta {w-c:+.8f} CI {interval(wb-cb)}')
        for age in AGES[:-1]:
            for panel in ('original', 'transfer'):
                n = sum(row[col] for row in sel['counts'][panel])
                b = np.array([[np.sum(a[key]) for a in records[s, age, panel]] for s in SEEDS]) / n
                delta = b[:, 1] - b[:, 0]
                print(f'age {age} {panel} | {unit} | pooled standard {b[:,0].mean():.8f} widefit {b[:,1].mean():.8f} delta {delta.mean():+.8f}; per-seed deltas {delta[0]:+.8f}, {delta[1]:+.8f}')


def main():
    require(sys.flags.isolated and not sys.flags.optimize, 'run python -I -B without -O')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive-only', action='store_true')
    args = parser.parse_args()
    verify_archive()
    if not args.archive_only:
        sel, records = verify_outputs()
        verify_exposure()
        report(sel, records)


if __name__ == '__main__':
    main()
