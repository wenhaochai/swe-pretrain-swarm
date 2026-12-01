"""Strict flat-source archive budget preflight. Never import submission code."""
import argparse
import ast
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import tarfile
import tempfile

JUDGE_SHA = '6be81f0b3af6be5fc31fc660656ea3bca2e67266a468264619c10db6653508a4'


def judge_reader(path):
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != JUDGE_SHA:
        raise ValueError('judge changed; review parser and update pin')
    tree = ast.parse(source)
    tree.body = [n for n in tree.body if
                 isinstance(n, ast.FunctionDef) and n.name == 'read_speedrun_budget' or
                 isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') in
                 ('SPEEDRUN_MAX_BUDGET', 'SPEEDRUN_DEFAULT_BUDGET')]
    assert len(tree.body) == 3
    env = dict(os=os, math=math, json=json)
    exec(compile(tree, str(path), 'exec'), env)
    return env['read_speedrun_budget']


def inspect_budget(archive, read_budget):
    raw = None
    seen = set()
    total = 0
    if archive.stat().st_size > 64 << 20:
        raise ValueError('preflight: archive too large')
    with tarfile.open(archive, 'r|gz') as tar:
        for m in tar:
            p = PurePosixPath(m.name)
            if str(p) == '.' and m.isdir():
                continue
            if len(p.parts) != 1 or p.is_absolute() or '..' in p.parts or not m.isfile():
                raise ValueError('preflight: require flat regular members')
            name = str(p)
            if name in seen:
                raise ValueError('preflight: duplicate member')
            seen.add(name)
            total += m.size
            if total > 64 << 20 or len(seen) > 2048:
                raise ValueError('preflight: flat source bounds exceeded')
            if name == 'budget.json':
                if m.size > 65536:
                    raise ValueError('preflight: budget metadata too large')
                raw = tar.extractfile(m).read()
    with tempfile.TemporaryDirectory() as tmp:
        if raw is not None:
            (Path(tmp) / 'budget.json').write_bytes(raw)
        seconds, declared = read_budget(tmp)
    return dict(seconds=seconds, seconds_declared=declared, budget_present=raw is not None,
                budget_sha256=None if raw is None else hashlib.sha256(raw).hexdigest(),
                adaptation_declared=False if raw is None else json.loads(raw.decode('utf-8')).get('test_time_adaptation',False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive', type=Path)
    ap.add_argument('--judge', type=Path, default=Path('/task/nanotb/judge.py'))
    args = ap.parse_args()
    print(json.dumps(inspect_budget(args.archive, judge_reader(args.judge)), indent=2))
