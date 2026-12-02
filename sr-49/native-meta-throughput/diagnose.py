"""CPU diagnostic only; run with `timeout 600 python -I diagnose.py /data/train`.
No row values leave memory. Not imported or included in any recipe.
Source: sr-49's 12534f5b scanner, /task/README.md split contract,
/opt/start/starter/train.py Arrow stream, sr-15/a4315bcc throughput precedent.
Gates: full offset row coverage; exact metadata, 256 stratified independent JSON
checks; trace substitution ALSO requires exact all-row ordered ID and metadata
agreement. Two end-to-end <80s scans (90s inherited deadline). Never infer that
normal selection metadata is sufficient for the separate extra identity guard.
"""
import time
START = time.monotonic()
import collections
import io
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
from pydantic_core import from_json


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(pairs):
    d = dict(pairs)
    check(len(d) == len(pairs), 'duplicate key')
    return d


def reject_constant(_):
    raise ValueError('non-JSON numeric constant')


def fields(d, view):
    check(type(d) is dict, 'not an object')
    check(isinstance(d['id'], str) and d['id'], 'missing identity')
    for k in ('instance_id', 'repo_key', 'repo'):
        check(d.get(k) is None or type(d[k]) is str, 'invalid text field')
    check('resolved' in d, 'missing resolved field')
    v = d['resolved']
    check(v is None or (type(v) in (int, bool) and v in (0, 1)), 'bad outcome')
    check(isinstance(d['text'], str) if view == 'sessions' else
          isinstance(d['messages'], list) and d['split'] == 'train', 'bad payload')
    def clean(s):
        return (s or '').replace('\t', ' ').replace('\n', ' ')
    return (d['id'], -1 if v is None else int(v), clean(d.get('repo_key') or d.get('repo')),
            clean(d.get('instance_id')))


def reference(line):
    # Separate JSON implementation and normalization from the candidate.
    r = from_json(line, allow_partial=False, allow_inf_nan=False, cache_strings=False)
    values = [r.get('repo_key') or r.get('repo') or '', r.get('instance_id') or '']
    return (r['id'], {None: -1, False: 0, True: 1}[r['resolved']],
            *(v.translate({9: 32, 10: 32}) for v in values))


def native(root, name):
    path = root / name
    check(path == path.resolve() and path.is_file(), 'missing or redirected input')
    return path


def scan(root, view, n, sample, baseline=None, deadline_s=None):
    t = time.monotonic()
    rows, seen, outcomes, repos, instances = [], set(), collections.Counter(), set(), set()
    mismatches = samples = alias_diff = missing_repo = missing_instance = repeated_id = 0
    count = 0
    with pa.input_stream(str(native(root, view + '.jsonl.gz')), compression='gzip') as raw, io.BufferedReader(raw, 1 << 20) as stream:
        while line := stream.readline((32 << 20) + 1):
            if deadline_s is not None and time.monotonic()-t >= deadline_s:
                print(json.dumps(dict(view=view, completed=False, rows_examined=count,
                                      wall_s=round(time.monotonic()-t,3))), flush=True)
                raise TimeoutError('incomplete; no alignment certified')
            check(count < n and len(line) <= 32 << 20 and line.endswith(b'\n'), 'row framing')
            obj = json.loads(line.decode('utf-8'), object_pairs_hook=unique, parse_constant=reject_constant)
            row = fields(obj, view)
            if count in sample:
                check(row == reference(line), 'independent parser mismatch')
                samples += 1
            if baseline is None:
                rows.append(row)
            else:
                mismatches += int(row != baseline[count])
            repeated_id += row[0] in seen
            seen.add(row[0]); outcomes[row[1]] += 1
            if row[2]: repos.add(row[2])
            if row[3]: instances.add(row[3])
            missing_repo += not row[2]; missing_instance += not row[3]
            alias_diff += obj.get('repo_key') != obj.get('repo')
            count += 1
    check(count == n and samples == len(sample), 'row count or sample coverage mismatch')
    print(json.dumps(dict(view=view, rows=count, independent_samples=samples, ordered_mismatches=mismatches if baseline is not None else None,
                          repeated_id=repeated_id, repos=len(repos), instances=len(instances), missing_repo=missing_repo,
                          missing_instance=missing_instance, unequal_raw_alias_rows=alias_diff, outcomes=dict(outcomes),
                          scan_s=round(time.monotonic()-t,3), cumulative_process_s=round(time.monotonic()-START,3))), flush=True)
    check(not repeated_id and not mismatches, 'ambiguous identity or ordered metadata mismatch')
    return rows


def main():
    root = Path(sys.argv[1]); check(root == Path('/data/train') == root.resolve(), 'only native train allowed')
    offsets = np.load(native(root, 'offsets.npy'), mmap_mode='r', allow_pickle=False)
    check(offsets.dtype == np.int64 and offsets.ndim == 2 and offsets.shape[1] == 2 and len(offsets) > 0, 'invalid offset schema')
    check(offsets[0, 0] == 0 and np.all(offsets[:, 0] < offsets[:, 1]) and np.all(offsets[:-1, 1] == offsets[1:, 0])
          and int(offsets[-1, 1])*4 == native(root,'tokens.bin').stat().st_size, 'invalid token spans')
    n = len(offsets); sample = set(np.linspace(0,n-1,min(256,n),dtype=np.int64))
    rows = scan(root, 'sessions', n, sample)
    scan(root, 'traces', n, sample, rows, deadline_s=80)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        # Don't leak corpus content via a parser exception.
        print(json.dumps({'status':'rejected', 'error_type':type(e).__name__, 'wall_s':round(time.monotonic()-START,3)}), flush=True)
        sys.exit(1)
