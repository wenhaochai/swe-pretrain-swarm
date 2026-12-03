"""Read-only: reconcile one sr-50 single-seed receipt with its indexed matched parent."""
import argparse
import json
import math
from pathlib import Path


CHECKS = ('offsets_check', 'roundtrip_check', 'causal_check', 'stateless_check')
METRICS = ('dev_bpb_tool_args', 'steps', 'train_wall_seconds', 'score_seconds', 'total_seconds')


def require(test, why):
    if not test:
        raise ValueError(why)


def report(status, attempt, rows):
    job = attempt['job']
    sha = attempt['submission_sha256']
    require(status['kind'] == 'status' and status['job'] == job, 'unexpected job')
    summary = {'job': job, 'state': status['state'], 'archive_sha256': sha}
    if status['state'] != 'completed':
        return {**summary, 'comparison': None, 'error': (status.get('returned') or {}).get('error')}
    r = status['returned']
    require(r['submission_sha256'] == sha, 'terminal archive mismatch')
    if not r['ok'] or r['over_budget'] or r.get('killed') or r.get('error'):
        return {**summary, 'comparison': None, 'error': r.get('error'), 'over_budget': r['over_budget']}
    require(set(r['seeds']) == {'0'}, 'expected single seed 0')
    seed = r['seeds']['0']
    require(seed['dev_access'] == [] and seed['exit_code'] == 0 and not seed['test_time_adaptation'], 'unexpected training access, exit or adaptation')
    require(all(seed[k] is True for k in CHECKS), 'scorer check did not pass')
    match = [x for x in rows if x.get('agent') == 'sr-50' and (s := x.get('source') or {}).get('job') == job and s.get('digest') == 'sha256:' + sha]
    if not match:
        return {**summary, 'comparison': None, 'index_pending': True}
    require(len(match) == 1, 'ambiguous indexed candidate')
    control = [x for x in rows if x['id'] == attempt['parent_record'] and (x.get('source') or {}).get('digest') == 'sha256:' + attempt['parent_submission_sha256']]
    require(len(control) == 1, 'matched parent absent or ambiguous')
    a, b = match[0]['numbers'], control[0]['numbers']
    for n in (a, b):
        require(n['ok'] and not n['over_budget'] and all(n[k] is True for k in CHECKS), 'ineligible indexed score')
        require(all(math.isfinite(n[k]) for k in METRICS), 'nonfinite metric')
    for k in METRICS:
        require(a[k] == (seed[k] if k == 'steps' else r[k]), f'index disagrees with direct result: {k}')
    return {**summary, 'candidate': match[0]['id'], 'control': control[0]['id'], 'dev_access': seed['dev_access'],
            'checks': {k: seed[k] for k in CHECKS}, 'comparison': {k: {'candidate': a[k], 'control': b[k], 'difference': a[k] - b[k]} for k in METRICS}}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('terminal', 'attempt', 'index'):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    with args.index.open() as f:
        print(json.dumps(report(json.loads(args.terminal.read_bytes()), json.loads(args.attempt.read_bytes()), list(map(json.loads, f))), indent=2))
