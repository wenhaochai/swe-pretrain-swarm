"""Cross-check the paired rank-zero observations against the independent step clock."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def audit(lines, clock, cpu=False):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from report_abba import report
    measured = report(lines, cpu)
    rows = [r for r in map(json.loads, lines) if 'arm' in r]
    if clock[0].get('event') != 'init' or clock[0]['world_size'] != measured['shape'][0]:
        raise ValueError('clock init does not match run')
    steps = clock[1:]
    if steps and steps[-1].get('event') == 'end':
        steps = steps[:-1]
    if len(rows) != len(steps):
        raise ValueError('need one clock record per arm update')
    between, within = [], []
    prior_end, prior_total = None, 0.
    arm_dt = {'A': [], 'B': []}
    for i, (row, step) in enumerate(zip(rows, steps)):
        dt, t0, total = (step[k] for k in ('dt', 't0', 'total'))
        arm_clock = row['clock_rank0_step_s']
        if (step['step'] != i+1 or not all(map(math.isfinite, (dt,t0,total,arm_clock))) or dt <= 0
                or abs(dt-arm_clock) > 1e-6 or abs(total-prior_total-dt) > 2e-6):
            raise ValueError(f'clock mismatch at arm update {i+1}')
        gap = None if prior_end is None else t0 - prior_end
        if gap is not None and gap < -2e-6:
            raise ValueError(f'overlapping clocks at arm update {i+1}')
        if not row['warmup']:
            arm_dt[row['arm']].append(dt)
            if gap is not None and not rows[i-1]['warmup']:
                (within if rows[i-1]['pair'] == row['pair'] else between).append(gap)
        prior_end, prior_total = t0+dt, total
    return dict(rank0_timed_median_ms={k:1000*median(v) for k,v in arm_dt.items()},
                slowest_rank_timed_median_ms=measured['median_step_ms'],
                within_timed_pair_gaps_ms=[round(g*1000,3) for g in within],
                between_timed_pair_gaps_ms=[round(g*1000,3) for g in between])


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path);p.add_argument('--cpu-smoke',action='store_true');a=p.parse_args()
    lines=(a.out/'abba.jsonl').read_text().splitlines();clock=list(map(json.loads,(a.out/'clock.jsonl').read_text().splitlines()))
    print(json.dumps(audit(lines,clock,a.cpu_smoke),indent=2,allow_nan=False))
