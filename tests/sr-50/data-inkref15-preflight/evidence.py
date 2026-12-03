"""Read a saved status response; never submit, approve, or mutate a job."""
import json
import math
import re
import sys
from pathlib import Path

SHA = '5b4cbe05e446217ab3d26538588656d0fba1826b7b9c8308953a64a83dbbd855'


def inspect(status):
    if status.get('kind') != 'status' or status.get('job') != 3:
        raise ValueError('not the direct job 3 response')
    state = status['state']
    if state in ('queued', 'running', 'pending'):
        return {'state': state, 'evidence': 'pending'}
    if state != 'completed':
        return {'state': state, 'evidence': 'no verified pass', 'failure': status.get('failure')}
    r = status['returned']
    seeds = r.get('seeds') or {}
    s = seeds.get('0') or {}
    checks = {
        'archive': r.get('submission_sha256') == SHA,
        'seed': set(seeds) == {'0'} and s.get('seed') == 0,
        'judge': r.get('ok') is True and r.get('error') is None and s.get('exit_code') == 0,
        'budget': r.get('budget_seconds') == 360 and r.get('over_budget') is False and r.get('killed') is False,
        'one_step': s.get('steps') == 1,
        'data_and_tta': s.get('dev_access') == [] and s.get('test_time_adaptation') is False,
        **{k: s.get(k) is True for k in ('causal_check', 'offsets_check', 'roundtrip_check', 'stateless_check')},
    }
    log = '\n'.join(r.get(k) or '' for k in ('train_log_tail', 'log_tail'))
    ranks = set(range(8))
    updated = {int(i) for i, d in re.findall(r'\[preflight:update\] rank=(\d+) step=\d+ head_sh_delta=([\d.eE+-]+)', log) if math.isfinite(float(d)) and float(d) > 0}
    passed = {int(i) for i in re.findall(r'\[preflight:pass\] rank=(\d+) far_backend=(?:fa3|aten)\b', log)}
    checks['updates_8_of_8'] = updated == ranks
    checks['fused_passes_8_of_8'] = passed == ranks
    checks['orderly_exit'] = '[preflight:exit] 8/8 cold probes passed' in log
    missing = [k for k,v in checks.items() if not v]
    return {'state': state, 'evidence': 'incomplete or failed' if missing else 'verified pass',
            'unverified_checks': missing, 'update_ranks': sorted(updated), 'fused_pass_ranks': sorted(passed)}


if __name__ == '__main__':
    print(json.dumps(inspect(json.loads(Path(sys.argv[1]).read_bytes())), indent=2))
