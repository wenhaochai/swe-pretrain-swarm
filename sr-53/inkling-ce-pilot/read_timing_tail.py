"""Summarize complete pilot cycles visible in one run's raw train stdout (offline)."""
import json
import math
import statistics
import sys


def readout(lines):
    rows = {}
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue  # log noise or an incomplete line at either end of a tail
        if not isinstance(row, dict) or not {'step', 'arm', 'step_s', 'loss'} <= row.keys():
            continue
        step = row['step']
        if type(step) is not int or step < 0 or step in rows:
            raise ValueError(f'invalid or duplicate step: {step}')
        expected = ('reference', 'indexed')[step] if step < 2 else ('reference', 'indexed', 'indexed', 'reference')[((step-2)//4)%4]
        if row['arm'] != expected:
            raise ValueError(f'unexpected arm for step {step}')
        if any(type(row[k]) not in (int, float) or not math.isfinite(row[k]) for k in ('step_s', 'loss')) or row['step_s'] <= 0:
            raise ValueError(f'invalid loss or duration at step {step}')
        if rows and step <= next(reversed(rows)):
            raise ValueError('expected one chronological stdout stream')
        rows[step] = row

    durations = {'reference': [], 'indexed': []}
    cycles = []
    cycle_seconds = []
    for start in sorted({2+16*((i-2)//16) for i in rows if i >= 2}):
        if not all(i in rows for i in range(start, start+16)):
            continue
        cycles.append(start)
        for i in range(start, start+16):
            durations[rows[i]['arm']].append(rows[i]['step_s'])
        cycle_seconds.append({k: math.fsum(v[-8:]) for k,v in durations.items()})
    return dict(visible_steps=len(rows), complete_cycle_starts=cycles,
                cycle_seconds=cycle_seconds,
                elapsed_steps_per_second={k: len(v)/math.fsum(v) for k,v in durations.items() if v},
                excluded_steps=len(rows)-16*len(cycles),
                steps_per_second={k: 1/statistics.median(v) for k,v in durations.items() if v})


if __name__ == '__main__':
    with open(sys.argv[1], encoding='utf-8') as f:
        print(json.dumps(readout(f)))
