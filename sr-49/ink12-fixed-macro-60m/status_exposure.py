"""Recover stage-weighted position counts from complete transition markers in judge status JSON."""
import argparse
import ast
import json
import re
from pathlib import Path


def exposure(status, arm):
    result = status['returned']
    if status['state'] != 'completed' or not result['ok']:
        raise ValueError('requires a valid completed result')
    log = result['train_log_tail']
    schedule = ast.literal_eval(re.search(r'^\[setup\].* stages=(\[.*\])$', log, re.M)[1])
    steps, billions = re.search(r'^\[done\] Inkling2Mini steps=(\d+) total_toks=([\d.]+)B', log, re.M).groups()
    steps = int(steps)
    if steps != result['seeds']['0']['steps']:
        raise ValueError('step count disagrees with judge')
    end = []
    for stage, step, t, b in re.findall(r'^\[stage-> (\d+)\] t=[\d.]+s step=(\d+) -> T=(\d+) B=(\d+)', log, re.M):
        i = int(stage)-1
        if i != len(end)+1 or (int(t), int(b)) != tuple(schedule[i][:2]):
            raise ValueError('invalid stage transition')
        end.append(int(step))  # rank 0 logs the step that just finished, not the next one
    end.append(steps)
    if len(end) != len(schedule):
        raise ValueError('missing stage transitions; cannot infer exposure')
    restore = re.findall(r'^\[depth\] 12 -> 18 after (\d+) short updates$', log, re.M)
    if (arm == 'progressive' and len(restore) != 1) or (arm != 'progressive' and restore):
        raise ValueError('depth restoration marker inconsistent with arm')
    short = int(restore[0]) if restore else steps if arm == 'fixed12' else 0
    if not 0 <= short <= steps:
        raise ValueError('invalid shallow step count')
    rows, previous = [], 0
    for (t,b,_), last in zip(schedule,end):
        if last <= previous:
            raise ValueError('empty or unordered stage')
        n = last-previous
        rows.append(dict(steps=n, positions=n*t*b, shallow_positions=max(0,min(short,last)-previous)*t*b))
        previous = last
    positions = sum(r['positions'] for r in rows)
    if f'{positions/1e9:.3f}' != billions:
        raise ValueError('reconstructed count disagrees with rounded trainer total')
    shallow = sum(r['shallow_positions'] for r in rows)
    return dict(arm=arm, steps=steps, stages=rows, positions=positions, shallow_steps=short,
                block_position_visits=18*positions-6*shallow, global_position_visits=3*positions-shallow)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('arm', choices=['control','progressive','fixed12']); p.add_argument('status', type=Path)
    a = p.parse_args()
    print(json.dumps(exposure(json.loads(a.status.read_text()), a.arm), indent=2))
