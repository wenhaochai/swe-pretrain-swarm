"""Read replay.json after a run. Never imported by the submitted trainer."""
import json
import math
import sys
from statistics import median


def analyze(rows):
    def key(row):
        return row['ckpt'], row['kind']

    arms = [(c, k) for c in (True, False) for k in ('stock', 'tiled', 'direct')]
    keys = list(map(key, rows))
    if len(keys) != 12 or set(keys[:6]) != set(arms) or keys[:6] != keys[6:][::-1]:
        raise ValueError('expected six distinct configurations followed in reverse')
    nbytes = rows[0]['arg_bytes']
    for r in rows:
        if nbytes <= 0 or r['arg_bytes'] != nbytes:
            raise ValueError('argument-byte denominator is empty or differs across blocks')
        if len(r['ms']) != 11 or len(r['losses']) != 11:
            raise ValueError('incomplete update trajectory')
        if not all(math.isfinite(x) and x > 0 for x in r['ms']):
            raise ValueError('invalid step time')
        if not all(math.isfinite(x) for x in [*r['losses'], r['train_arg_bpb'], r['peak_gib']]):
            raise ValueError('nonfinite measurement')
    paired = {key_: [r for r in rows if key(r) == key_] for key_ in arms}
    report = {}
    def contrast(name, baseline, candidate):
        pairs = list(zip(paired[baseline], paired[candidate]))
        ratio = [median(a['ms'][3:]) / median(b['ms'][3:]) for a, b in pairs]
        report[name] = dict(
            stock_or_split_ms=[median(a['ms'][3:]) for a, b in pairs],
            candidate_ms=[median(b['ms'][3:]) for a, b in pairs],
            speed_ratio_by_half=ratio, faster_both_halves=all(v > 1 for v in ratio),
            paired_peak_delta_gib=[b['peak_gib'] - a['peak_gib'] for a, b in pairs],
            max_abs_loss_delta=max(abs(x-y) for a, b in pairs for x, y in zip(a['losses'], b['losses'])),
            max_abs_train_arg_bpb_delta=max(abs(a['train_arg_bpb']-b['train_arg_bpb']) for a,b in pairs),
        )
    for ckpt in (True, False):
        for kind in ('tiled', 'direct'):
            contrast(f"{'split' if ckpt else 'off'}-{kind}-vs-stock", (ckpt, 'stock'), (ckpt, kind))
    for kind in ('stock', 'tiled', 'direct'):
        contrast(f'{kind}-off-vs-split', (True, kind), (False, kind))
    return report


if __name__ == '__main__':
    with open(sys.argv[1]) as f:
        print(json.dumps(analyze(json.load(f)), indent=2, allow_nan=False))
