"""Verify the pack.py output without extracting or executing the archive.

python -I verify_archive.py archive.tar.gz [--job5-archive ORIGINAL] [--expect-sha256 SHA]
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
TRUNK = '12534f5b0a585e4d91d4948f99b79169035456dd'
BASE = 'sr-49/ink18-system-macro-60m/recipe'
JOB5 = 'a5870a938aedfdf7891bc8169094fd3124c74219f66de0c4ce79b8a0e3f60f79'


def git(*args):
    return subprocess.check_output(['git', '-C', str(HERE), *args])


def contents(path, names):
    with tarfile.open(path, 'r:gz') as tf:
        members = tf.getmembers()
        assert len(members) == len(names) and {m.name for m in members} == names
        assert all(m.isfile() and m.size < 1024 * 1024 for m in members)
        return {m.name: tf.extractfile(m).read() for m in members}


def definitions(src):
    return {n.name: ast.dump(n) for n in ast.parse(src).body
            if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('archive', type=Path)
    ap.add_argument('--job5-archive', type=Path)
    ap.add_argument('--expect-sha256')
    a = ap.parse_args()
    base_names = set(git('ls-tree', '--full-tree', '--name-only', TRUNK + ':' + BASE).decode().splitlines())
    base = {k: git('show', f'{TRUNK}:{BASE}/{k}') for k in base_names}
    if a.job5_archive:
        assert hashlib.sha256(a.job5_archive.read_bytes()).hexdigest() == JOB5
        assert contents(a.job5_archive, base_names) == base
    names = base_names | {'extra_slot.py'}
    src = contents(a.archive, names)
    unchanged = sorted(k for k in base if src[k] == base[k])
    assert set(unchanged) == base_names - {'train.py'}
    for k, v in src.items():
        assert (HERE / 'recipe' / k).read_bytes() == v
    old, new = (definitions(s['train.py']) for s in (base, src))
    touched = sorted(k for k in old if new.get(k) != old[k])
    assert set(touched) <= {'_run_main', 'StageLoader', 'parse'}, touched
    def nested(src):
        main = next(n for n in ast.parse(src).body if getattr(n, 'name', None) == '_run_main')
        return {n.name: ast.dump(n) for n in ast.walk(main) if isinstance(n, ast.FunctionDef) and n is not main}
    orig_inner, new_inner = [nested(s['train.py']) for s in (base, src)]
    assert all(new_inner.get(k) == v for k, v in orig_inner.items()), 'native training computation changed'
    assert json.loads(src['budget.json']) == {'seconds': 3600, 'test_time_adaptation': False}
    digest = hashlib.sha256(a.archive.read_bytes()).hexdigest()
    if a.expect_sha256:
        assert digest == a.expect_sha256
    print(json.dumps(dict(submission_sha256=digest, bytes=a.archive.stat().st_size,
                          files=len(src), files_identical_to_job5=unchanged,
                          changed_existing_definitions=touched, new_recipe_files=sorted(names-base_names),
                          source_only=True, original_archive_checked=bool(a.job5_archive)), indent=2))


if __name__ == '__main__':
    main()
