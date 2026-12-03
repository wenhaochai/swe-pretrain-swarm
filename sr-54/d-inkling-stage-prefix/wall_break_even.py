"""Fixed-step wall-time sensitivity, not a BPB predictor. Inputs are A-minus-B ms/update."""
import argparse
import json
import math
from pathlib import Path


def projection(result, delta_ms, extra_seconds):
    switches = [0, *result['stage_switch_steps'], result['steps']]
    counts = [b-a for a,b in zip(switches, switches[1:])]
    if any(n<=0 for n in counts) or len(counts)!=len(delta_ms):
        raise ValueError('need one delta per ordered nonempty stage')
    if not all(math.isfinite(v) for v in [*delta_ms, extra_seconds]):
        raise ValueError('non-finite time')
    saved = [n*d/1000 for n,d in zip(counts,delta_ms)]
    net = sum(saved) - extra_seconds
    total = result['total_seconds'] - net
    if total <= 0:
        raise ValueError('impossible projected total')
    return {'fixed_stage_steps': counts, 'per_stage_saved_seconds': saved,
            'max_extra_seconds_to_break_even':sum(saved), 'net_saved_seconds':net,
            'projected_total_seconds': total, 'projected_total_speedup':result['total_seconds']/total}


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('baseline_attempt',type=Path)
    p.add_argument('--delta-ms',nargs=3,type=float,required=True,metavar=('S1','S2','S3'))
    p.add_argument('--extra-seconds',type=float,required=True,help='B minus A wall outside measured updates, including extra compilation/setup/scoring')
    a=p.parse_args();print(json.dumps(projection(json.loads(a.baseline_attempt.read_text())['result'],a.delta_ms,a.extra_seconds),indent=2))
