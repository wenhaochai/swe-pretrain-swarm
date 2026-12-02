"""Read official one-hour results. Supply job numbers from dispatch receipts, not guesses."""
import argparse
import json
import math
from pathlib import Path

DIGESTS = {
    'control': '59dfd4bb2f7d323bb773e3239cc39b5f3c3f9ed68f278c48c64b160b220797c6',
    'args8': '7a3a65f2266797bf8ba09ef442a282c505289914a6f0e3f28bb21cba260b9dbb',
}


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def inspect(rows, arm, job):
    if job is None:
        return {'state': 'no_job_provided'}
    matches = [r for r in rows if r.get('kind') == 'auto_train' and r.get('agent') == 'sr-51'
               and r.get('source', {}).get('job') == job]
    if not matches:
        return {'state': 'pending_index', 'job': job}
    if len(matches) != 1:
        return {'state': 'ambiguous', 'job': job, 'rows': len(matches)}
    row, = matches
    src = row['source']; n = row.get('numbers'); faults = []
    if (src.get('grant') != 'train' or type(src.get('job')) is not int or
            str(src.get('digest')).removeprefix('sha256:') != DIGESTS[arm]):
        return {'state': 'identity_mismatch', 'job': job, 'id': row.get('id')}
    if not isinstance(n, dict):
        return {'state': 'invalid', 'job': job, 'faults': ['numbers']}
    for k in ('ok', 'roundtrip_check', 'offsets_check', 'causal_check', 'stateless_check', 'budget_declared'):
        if n.get(k) is not True: faults.append(k)
    for k in ('killed', 'test_time_adaptation'):
        if n.get(k) is not False: faults.append(k)
    if n.get('mode') != 'speedrun': faults.append('mode')
    if n.get('budget_seconds') != 3600: faults.append('budget_seconds')
    if n.get('error') is not None: faults.append('error')
    keys = ('train_wall_seconds', 'score_seconds', 'total_seconds', 'dev_bpb_tool_args', 'steps')
    metrics = {k: n.get(k) for k in keys}
    for k in keys[:3]:
        if not finite(metrics[k]) or metrics[k] <= 0: faults.append(k)
    if not finite(metrics[keys[3]]) or metrics[keys[3]] < 0: faults.append(keys[3])
    if type(metrics['steps']) is not int or metrics['steps'] <= 0: faults.append('steps')
    if not any(k in faults for k in keys[:3]):
        if abs(metrics['total_seconds'] - metrics['train_wall_seconds'] - metrics['score_seconds']) > 1.0:
            faults.append('timing_sum')
    if type(n.get('over_budget')) is not bool: faults.append('over_budget')
    over = n.get('over_budget') is True or (finite(metrics['total_seconds']) and metrics['total_seconds'] > 3600)
    return dict(state='over_budget' if over else ('invalid' if faults else 'valid'), job=job,
                id=row.get('id'), faults=faults, **{k: v if finite(v) else None for k,v in metrics.items()})


def compare(rows, control_job=None, args8_job=None):
    if control_job is not None and control_job == args8_job: raise ValueError('distinct jobs required')
    out = {k: inspect(rows, k, j) for k,j in [('control', control_job), ('args8', args8_job)]}
    if all(v['state'] == 'valid' for v in out.values()):
        out['args8_minus_control_bpb'] = out['args8']['dev_bpb_tool_args'] - out['control']['dev_bpb_tool_args']
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('index', type=Path); ap.add_argument('--control-job', type=int); ap.add_argument('--args8-job', type=int)
    a = ap.parse_args()
    with a.index.open() as f: rows = [json.loads(s) for s in f if s.strip()]
    print(json.dumps(compare(rows, a.control_job, a.args8_job), indent=2, allow_nan=False,
                     default=str))
