"""Read-only comparison of the /381 v1 control and shortboost speedrun archives."""
import argparse
import hashlib
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ARMS = {
    'control': ('data-inkref15-control', 'df0856bf0032130def87f1b193d83304b8fd3e3df757b732b196382360d57149'),
    'treatment': ('data-inkref15-shortboost', 'bc85ae801f61445c77124cf69ff59abea274ef4cd9f49ea653ec4745c966fdbd'),
}
REF = {'version': 'v1', 'record': 'nanotb/381',
       'archive_sha256': '3dbd727047700dba4a3d6907a31dd7101101b1b943505c4e0159ad0a7730774c'}
CHECKS = ('roundtrip_check', 'causal_check', 'offsets_check', 'stateless_check')
TIMES = ('train_wall_seconds', 'score_seconds', 'total_seconds', 'wall_seconds')
RANK = 'dev_bpb_tool_args'
BPBS = (RANK, 'dev_bpb', 'dev_bpb_reply', 'dev_bpb_tool_call')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_pins(root=ROOT):
    refs = []
    for arm, (name, sha) in ARMS.items():
        directory = root / 'sr-50' / name
        attempt = json.loads((directory / 'attempt.json').read_bytes())
        require(hashlib.sha256((directory / 'submission.tar.gz').read_bytes()).hexdigest()
                == attempt['submission_sha256'] == sha, f'{name}: local archive identity mismatch')
        require(attempt['branch'] == 'sr-50/' + name, f'{name}: manifest branch mismatch')
        if arm == 'treatment':
            require(attempt['control_sha256'] == ARMS['control'][1], 'treatment control pin mismatch')
        refs.append(attempt['reference'])
    require(refs[0] == refs[1] and all(refs[0][k] == v for k, v in REF.items()),
            'local references do not match preregistered /381 v1')


def candidates(index, sha):
    for row in index:
        if row.get('kind') != 'auto_train' or row.get('agent') != 'sr-50':
            continue
        digests = [f.get('sha256') for f in row.get('files', [])]
        if (sha in digests or row['source'].get('digest') == 'sha256:' + sha
                or row.get('numbers', {}).get('submission_sha256') == sha):
            yield row


def audit(data):
    require(data.get('arch_valid', True) is True and data.get('audit_compliant', True) is True
            and str(data.get('audit_verdict')).upper() not in ('FAIL', 'VIOLATION', 'AUDIT_ERROR'),
            'invalid or under audit')


def valid_index(row, sha):
    require(row['source']['grant'] == 'train' and row['source']['digest'] == 'sha256:' + sha
            and [f['sha256'] for f in row['files']] == [sha], 'conflicting archive identity')
    n = row['numbers']
    require(n.get('submission_sha256', sha) == sha, 'conflicting numbers digest')
    require(n['ok'] is True and n['error'] is None, f"unsuccessful run: {n.get('error')}")
    require(n['mode'] == 'speedrun' and all(n[k] is True for k in CHECKS), 'invalid speedrun checks')
    for k in ('over_budget', 'killed', 'test_time_adaptation'):
        require(n[k] is False, f'invalid {k}')
    audit(n)
    a = row.get('audit', {})
    audit({'audit_verdict': a.get('verdict'), 'audit_compliant': a.get('compliant', True)})
    for k in (*BPBS, *TIMES):
        v = n[k]
        require(type(v) in (int, float) and math.isfinite(v) and v >= 0, f'invalid {k}')
    require(n['wall_seconds'] >= n['total_seconds'], 'outer wall shorter than measured total')
    require(0 < n['train_wall_seconds'] and 0 < n['score_seconds'] and
            n['train_wall_seconds'] + n['score_seconds'] <= n['total_seconds'] + 1e-6 and
            n['total_seconds'] <= 900, 'invalid timing or measured total exceeds 900 s')
    require(type(n['steps']) is int and n['steps'] > 0, 'invalid steps')
    return {k: n[k] for k in (*BPBS, *TIMES, 'steps')}


def checked_result(path, row, sha):
    result = json.loads(path.read_bytes())
    if 'state' in result or 'returned' in result:
        require(result['kind'] == 'status' and result['state'] == 'completed'
                and result['job'] == row['source']['job'], 'terminal state/job mismatch')
        result = result['returned']
    require(result['submission_sha256'] == sha, 'result archive mismatch')
    require(len(result['seeds']) == 1, 'expected exactly one seed')
    key, s = next(iter(result['seeds'].items()))
    require(type(s['seed']) is int and key == str(s['seed']), 'inconsistent seed evidence')
    require(type(s['exit_code']) is int and s['exit_code'] == 0 and s['dev_access'] == []
            and result.get('dev_access', []) == [], 'invalid training exit or dev access')
    audit(result)
    # The returned summary omits some checks which the collector promotes from seeds.
    n = row['numbers']
    for obj, keys in ((result, ('ok', 'error', 'mode', 'killed', 'over_budget', *BPBS, *TIMES,
                                'roundtrip_check', 'causal_check')),
                      (s, (*CHECKS, 'killed', 'over_budget', 'test_time_adaptation', *BPBS,
                           'train_wall_seconds', 'score_seconds', 'total_seconds', 'steps'))):
        for k in keys:
            require(obj[k] == n[k] and isinstance(obj[k], bool) == isinstance(n[k], bool),
                    f'index/result {k} mismatch')
    for k in (*CHECKS, 'test_time_adaptation'):
        require(result.get(k, n[k]) is n[k], f'contradictory result {k}')
    clock = s['clock_seconds']
    require(type(clock) in (int, float) and math.isfinite(clock) and clock >= 0, 'invalid clock_seconds')
    tokens = s.get('total_tokens')
    require(tokens is None or type(tokens) is int and tokens > 0, 'invalid total_tokens')
    # The pinned trainer's final line reports *rounded billions*, not an exact count.
    done = re.findall(r'^\[done\] ensemble=\d+ total_steps=(\d+) total_toks=(\d+\.\d{3})B ',
                      result.get('train_log_tail', ''), re.MULTILINE)
    rounded_b = done[0][1] if len(done) == 1 and int(done[0][0]) == n['steps'] else None
    return {'seed': s['seed'], 'clock_seconds': clock, 'training_tokens': tokens,
            'training_tokens_billions_rounded': rounded_b}


def arm_report(index, sha, result):
    arm = {'archive_sha256': sha}
    try:
        rows = list(candidates(index, sha))
        if not rows:
            if result is not None:
                require(not result.exists(), 'result supplied without matching official index row')
            return dict(arm, status='missing', reason='no official archive match')
        require(len(rows) == 1, 'multiple official rows match this archive; ambiguous run')
        row, = rows
        arm.update(record=row['id'], run=row['source']['run'], job=row['source']['job'])
        arm.update(valid_index(row, sha))
        if result is None or not result.exists():
            return dict(arm, status='missing', reason='missing seed-bearing result')
        arm.update(checked_result(result, row, sha))
        return dict(arm, status='valid')
    except (ValueError, KeyError, TypeError, AttributeError, OSError, OverflowError) as exc:
        return dict(arm, status='failed', reason=str(exc))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True, help='local official index.jsonl snapshot')
    for arm in ARMS:
        parser.add_argument(f'--{arm}-result', type=Path, help='local saved terminal status or returned payload')
    args = parser.parse_args(argv)
    report = {}
    try:
        check_pins()
        with args.index.open() as f:
            index = [json.loads(line) for line in f if line.strip()]
        arms = {k: arm_report(index, sha, getattr(args, k + '_result')) for k, (_, sha) in ARMS.items()}
        status = [a['status'] for a in arms.values()]
        report = {'reference': REF, **arms}
        if 'failed' in status:
            report['status'] = 'failed'
        elif 'missing' in status:
            report['status'] = 'missing'
        else:
            c, t = arms['control'], arms['treatment']
            require(c['seed'] == t['seed'], 'different seeds')
            report.update(status='matched', treatment_minus_control_dev_bpb_tool_args=t[RANK] - c[RANK])
    except (KeyError, ValueError, TypeError, OSError) as exc:
        report.update(status='failed', reason=str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return {'matched': 0, 'missing': 1, 'failed': 2}[report['status']]


if __name__ == '__main__':
    raise SystemExit(main())
