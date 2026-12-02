"""Analyze rank-max step traces without treating successive updates as independent.

The main trainer statistic is the median complete-cycle A/B. As a sensitivity
check, combine adjacent ABBA + BAAB cycles; each arm then appears first once.
Report how many of these eight-step blocks favor B and their median speedup.
These descriptive figures do not establish time-to-quality or a confidence bound.
"""
import argparse
import json
import math
from pathlib import Path
import statistics


def analyze(rows):
    if not rows or [r['step'] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError('expected a contiguous step trace starting at 1')
    if all(r['phase'] == 'stock_only' and r['arm'] == 'A' for r in rows):
        return {'status': 'stock_only', 'stock_steps': len(rows)}
    if any(r['phase'] not in ('warmup', 'measure') for r in rows):
        raise ValueError('mixed or unknown phases')
    measured = [r for r in rows if r['phase'] == 'measure']
    if rows[len(rows) - len(measured):] != measured:
        raise ValueError('warmup after measurement')
    if any(r['arm'] not in 'AB' or len(r['arm']) != 1 or not math.isfinite(r['rank_max_step_s'])
           or r['rank_max_step_s'] <= 0 for r in measured):
        raise ValueError('invalid arm or rank-max duration')
    # This analysis is for the published --ar_ab=1 configuration only.
    cycle = {'ABBA': [], 'BAAB': []}
    ratios, balanced = [], []
    def means(block):
        return [statistics.mean(r['rank_max_step_s'] for r in block if r['arm'] == arm) for arm in 'AB']
    for start in range(0, len(measured), 4):
        part = measured[start:start + 4]
        order = 'ABBA' if start % 8 == 0 else 'BAAB'
        if ''.join(r['arm'] for r in part) != order[:len(part)]:
            raise ValueError(f'unexpected order starting at step {part[0]["step"]}')
        if len(part) < 4:
            break
        a, b = means(part)
        cycle[order].append(a / b)
        ratios.append(a / b)
        if order == 'BAAB':
            a, b = means(measured[start - 4:start + 4])
            balanced.append(a / b)
    def median(xs):
        return statistics.median(xs) if xs else None
    return dict(status='timed' if ratios else 'insufficient_steps', complete_cycles=len(ratios),
                excluded_tail_steps=len(measured) % 4, median_cycle_A_over_B=median(ratios),
                median_by_order={k: median(v) for k, v in cycle.items()},
                complete_eight_step_blocks=len(balanced), eight_step_blocks_favoring_B=sum(x > 1 for x in balanced),
                median_eight_step_A_over_B=median(balanced))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('trace', type=Path)
    args = ap.parse_args()
    print(json.dumps(analyze([json.loads(l) for l in args.trace.read_text().splitlines()]), indent=1))
