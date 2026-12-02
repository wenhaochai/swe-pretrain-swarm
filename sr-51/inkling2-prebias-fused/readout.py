"""Read job 3's official result by archive digest; never treat a missing result as a score."""
import argparse
import json
from pathlib import Path

CONTROL = '8f261fda8e4f81c93432f7888e800eaab008649c16586733dcd707cd87e862a1'
OWNER_BPB = 0.1670  # Rounded owner result, not an archive-matched replicate.
CHECKS = ('ok', 'roundtrip_check', 'offsets_check', 'causal_check', 'stateless_check')


def verified(row):
    return (all(row.get(k) is True for k in CHECKS)
            and row.get('test_time_adaptation') is False and row.get('mode') == 'speedrun'
            and row.get('killed') is False and row.get('over_budget') is False
            and isinstance(row.get('dev_bpb_tool_args'), (int, float))
            and (row.get('total_seconds') or 0) > 0)


def report(index, digest):
    results = {}
    for line, text in enumerate(index, 1):
        record = json.loads(text)
        source = record.get('source') or {}
        key = source.get('digest', '').removeprefix('sha256:')
        if record.get('kind') != 'auto_train' or key not in (digest, CONTROL):
            continue
        if key == digest and (record.get('agent'), source.get('job')) != ('sr-51', 3):
            continue
        if key in results:
            raise ValueError(f'ambiguous official rows for {key}')
        results[key] = (line, record['numbers'])
    if digest not in results:
        return {'state': 'no official row', 'digest': digest}
    line, row = results[digest]
    out = {'entry': line, 'digest': digest, 'numbers': row}
    if not verified(row):
        return dict(out, state='not a verified static result')
    if row.get('steps') != 4959:
        return dict(out, state='verified, but not equal-step')
    out.update(state='verified, equal-step', delta_vs_owner_rounded=row['dev_bpb_tool_args'] - OWNER_BPB)
    if CONTROL in results:
        control_line, ref = results[CONTROL]
        if verified(ref) and ref.get('steps') == 4959:
            out.update(control_entry=control_line,
                       bpb_delta=row['dev_bpb_tool_args'] - ref['dev_bpb_tool_args'],
                       total_seconds_delta=row['total_seconds'] - ref['total_seconds'])
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('index', type=Path, nargs='?', default=Path('/shared/nanotb/index.jsonl'))
    args = p.parse_args()
    digest = json.loads(Path(__file__).with_name('attempt.json').read_text())['submission_sha256']
    with args.index.open() as f:
        print(json.dumps(report(f, digest), indent=2))
