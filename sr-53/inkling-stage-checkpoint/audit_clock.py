"""Read saved config.json and clock.jsonl; never load weights or score text."""
import argparse
import json
import math
from pathlib import Path


def audit(summary, events):
    if not events or events[0].get('event') != 'init' or events[0]['world_size'] != 8:
        raise ValueError('expected an eight-rank clock init')
    rows = events[1:]
    if rows and rows[-1].get('event') == 'end':
        rows = rows[:-1]
    stages = summary['stages']
    if not rows or len(rows) != summary['steps'] or sum(s['steps'] for s in stages) != len(rows):
        raise ValueError('incomplete run: stage, summary and clock counts must agree')
    if sum(s['steps'] * s['T'] * s['B'] for s in stages) != summary['total_tokens']:
        raise ValueError('global token count mismatch')
    prior_total = prior_end = 0.
    for step, r in enumerate(rows, 1):
        dt, start, total = (r[k] for k in ('dt','t0','total'))
        if (r['step'] != step or not all(map(math.isfinite, (dt,start,total))) or dt <= 0 or
                start + 2e-6 < prior_end or abs(prior_total + dt - total) > 2e-6):
            raise ValueError(f'inconsistent clock at update {step}')
        prior_total, prior_end = total, start + dt
    if not math.isfinite(summary['clock_s']) or abs(prior_total - summary['clock_s']) > .00051:
        raise ValueError('clock total differs from saved summary')
    offset, reports = 0, []
    for i, s in enumerate(stages, 1):
        if s['stage'] != i or min(s['T'],s['B'],s['steps']) <= 0 or s['B'] % 8:
            raise ValueError(f'invalid stage {i}')
        block = rows[offset:offset + s['steps']]
        seconds = sum(r['dt'] for r in block)
        n_tokens = s['steps'] * s['T'] * s['B']
        span = block[-1]['t0'] + block[-1]['dt'] - block[0]['t0']
        reports.append(dict(stage=i, T=s['T'], global_batch=s['B'], updates=s['steps'], tokens=n_tokens,
                            rank0_mean_ms=1000 * seconds / len(block), rank0_clock_tok_s=n_tokens / seconds,
                            within_stage_gap_s=span-seconds,
                            preceding_transition_gap_s=None if not offset else block[0]['t0'] -
                            (rows[offset-1]['t0'] + rows[offset-1]['dt'])))
        offset += len(block)
    return dict(stages=reports, first_to_last_span_s=prior_end-rows[0]['t0'], clock_s=prior_total,
                certified_shapes=summary.get('certified_uncheckpointed_shapes'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('out', type=Path); a=p.parse_args()
    summary = json.loads((a.out/'config.json').read_text())['train_summary']
    events = [json.loads(l) for l in (a.out/'clock.jsonl').read_text().splitlines()]
    print(json.dumps(audit(summary, events), indent=2, allow_nan=False))
