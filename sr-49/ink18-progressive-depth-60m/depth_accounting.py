"""Summarize one completed trainer config: input positions, not scored bytes or FLOPs.

python -IB depth_accounting.py {control,progressive} /path/to/ckpt/config.json
"""
import argparse
import json
from pathlib import Path


def summarize(config, arm):
    m, s = config['model'], config['train_summary']
    if (m['layers'], m['loop_num_passes']) != (18, 1):
        raise ValueError('expected a one-pass 18-layer model')
    short = s['depth_short_steps'] if arm == 'progressive' else s.get('depth_short_steps', 0)
    if not 0 <= short <= s['steps'] or (arm == 'control' and short != 0):
        raise ValueError('inconsistent depth count')
    done = tokens = short_tokens = 0
    stages = []
    for i, stage in enumerate(s['stages'], 1):
        n, t, b = (stage[k] for k in ('steps', 'T', 'B'))
        if i != stage['stage'] or min(n, t, b) <= 0:
            raise ValueError('invalid stage')
        parked = min(n, max(0, short - done))
        short_tokens += parked * t * b
        tokens += n * t * b
        done += n
        stages.append(dict(stage=i, steps=n, short_steps=parked, input_positions=n*t*b))
    if (tokens, done) != (s['total_tokens'], s['steps']):
        raise ValueError('stage totals disagree with trainer')
    return dict(arm=arm, steps=done, input_positions=tokens, short_steps=short,
                short_input_positions=short_tokens, block_visits=18*done-6*short,
                global_visits=3*done-short, block_position_visits=18*tokens-6*short_tokens,
                global_position_visits=3*tokens-short_tokens, stages=stages)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=['control','progressive']); p.add_argument('config', type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(json.loads(args.config.read_text()), args.arm), indent=2))
