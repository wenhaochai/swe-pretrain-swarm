"""Audit GLOBAL model input positions in a fasttag trainer summary. No scheduler access."""
import argparse
import json


def integer(x, lower):
    if type(x) is not int or x < lower:
        raise ValueError(f'expected integer >= {lower}, got {x!r}')
    return x


def exposure(stages, *, steps=None, total_tokens=None):
    if not isinstance(stages, list) or not stages:
        raise ValueError('no stage records')
    stage_counts = []
    n = 0
    for i, row in enumerate(stages, 1):
        if 'stage' in row and integer(row['stage'], 1) != i:
            raise ValueError('out-of-order or missing stage')
        t, b, s = (integer(row[k], lo) for k, lo in [('T',1),('B',1),('steps',0)])
        stage_counts.append(t*b*s)
        n += s
    count = sum(stage_counts)
    if steps is not None and n != integer(steps, 0):
        raise ValueError('steps do not reconcile')
    if total_tokens is not None and count != integer(total_tokens, 0):
        raise ValueError('exposure does not reconcile')
    return dict(stage_tokens=stage_counts, steps=n, exposure=count,
                checked_steps=steps is not None, checked_tokens=total_tokens is not None)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('trainer_config'); args = p.parse_args()
    with open(args.trainer_config) as f: s = json.load(f)['train_summary']
    print(json.dumps(exposure(s['stages'], steps=s['steps'], total_tokens=s['total_tokens']), indent=2))
