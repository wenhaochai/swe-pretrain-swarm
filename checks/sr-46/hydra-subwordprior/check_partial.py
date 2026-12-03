"""Check the one-seed aggregate snapshot without importing the experiment."""
import hashlib
import json
import math
import sys
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def close(x, y, label):
    require(math.isclose(x, y, rel_tol=0, abs_tol=1e-9), f'{label}: {x} != {y}')


def audit(path, reference):
    data = json.loads(path.read_bytes())
    raw = reference.read_bytes()
    ref = json.loads(raw)
    require(hashlib.sha256(raw).hexdigest() == data['reference_sha256'] ==
            '9ea72b5e32c230b95fe2a025acf1ef39ac71214778af507b884b144a27588742', 'reference digest')
    require(hashlib.sha256(Path(__file__).with_name('run.py').read_bytes()).hexdigest() ==
            data['source_sha256'] == 'da80ab7bc656ce90c9824da4d6ede65b7e798764dcbdb2a71d912f584a0e853d', 'runner digest')
    for key in ('stage_sha256', 'vocab', 'seeds', 'steps', 'batch', 'train_context',
                'fit_windows', 'per_repo_bytes', 'per_repo_targets'):
        require(data[key] == ref[key], f'reference mismatch: {key}')
    require(set(data['runs']) == {'46211'} and 'seconds' not in data, 'expected unfinished one-seed snapshot')
    require((data['strength'], data['smoothing'], data['fit_arg_tokens'], data['fit_lexical_tokens']) ==
            (0.5, 1, 64839, data['fit_windows'] * (data['train_context'] - 2)), 'prior fit metadata')
    byte_counts, targets = data['per_repo_bytes'], data['per_repo_targets']
    nb, nt = sum(byte_counts), sum(targets)
    require((len(byte_counts), len(targets), nb, nt) == (14, 14, 3924, 1562), 'argument denominators')
    run = data['runs']['46211']
    other = run['other_token_count']
    # 14 x 1023 lexical IDs; the first ID in each pack has no context; EOS is not lexical.
    require(other == 12746 == 14 * (1023 - 1) - nt, 'off-target denominator')
    a, b = run['argument_bits']
    c, d = run['other_bits']
    control = ref['runs']['46211']['4096']
    for bits in (a, b, c, d, control['per_repo_bits']):
        require(len(bits) == 14 and all(math.isfinite(x) and x >= 0 for x in bits), 'invalid bit vector')
    err = max(abs(x-y) for x, y in zip(a, control['per_repo_bits']))
    close(err, 0, 'per-repo control bits')
    at, bt, ct, dt = map(math.fsum, (a, b, c, d))
    close(at/nb, control['bpb'], 'pooled reference BPB')
    for key, pair in [('arg_bpb', (at/nb, bt/nb)), ('other_bits_per_token', (ct/other, dt/other))]:
        require(len(run[key]) == 2, f'{key} shape')
        for saved, computed in zip(run[key], pair):
            close(saved, computed, key)
    close(run['delta'], (bt-at)/nb, 'arg BPB delta')
    wins = sum(y < x for x, y in zip(a, b))
    worse = sum(y > x for x, y in zip(c, d))
    require(run['wins'] == wins, 'argument win count')
    print('repo_index arg_bytes arg_targets arg_before_bits arg_after_bits other_before_bits other_after_bits')
    for i, row in enumerate(zip(byte_counts, targets, a, b, c, d), 1):
        print(i, *row)
    print(f'46211 only; reference max abs error {err:.3g} bits')
    print(f'argument: {at:.6f} -> {bt:.6f} bits / {nb} bytes ({nt} targets); '
          f'{at/nb:.9f} -> {bt/nb:.9f} BPB, delta {(bt-at)/nb:+.9f}, {wins}/14 improved')
    print(f'other: {ct:.6f} -> {dt:.6f} bits / {other} tokens; '
          f'{ct/other:.9f} -> {dt/other:.9f} bits/token, delta {(dt-ct)/other:+.9f}, {worse}/14 worsened')
    print(f'all lexical targets: {(bt-at)+(dt-ct):+.6f} bits / {nt+other} tokens')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit('usage: check_partial.py PARTIAL_JSON REFERENCE_JSON')
    audit(*map(Path, sys.argv[1:]))
