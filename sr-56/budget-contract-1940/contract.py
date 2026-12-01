"""Compare the pinned sandbox reader with the 19:40 announced contract.

The latter is a compatibility model, not an execution of the deployed judge.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'archive-budget-preflight'))
from preflight import inspect_budget, judge_reader


def announced_reader(local):
    def read(directory):
        try:
            return local(directory)
        except ValueError:
            # Only override the known key-presence bug. Leave cap parsing,
            # JSON decoding, file validation and all typed-field errors alone.
            p = Path(directory) / 'budget.json'
            if p.is_symlink() or not p.is_file():
                raise
            try:
                obj = json.loads(p.read_text(encoding='utf-8'))
            except (ValueError, UnicodeError):
                return local(directory)
            if not isinstance(obj, dict) or 'seconds' in obj or 'test_time_adaptation' in obj:
                raise
            with tempfile.TemporaryDirectory() as empty:
                return local(empty)
    return read


def compare(archive, reader):
    out = {}
    for label, fn in [('installed_legacy',reader),('announced_contract_model',announced_reader(reader))]:
        try:
            out[label] = inspect_budget(archive,fn)
        except ValueError as e:
            out[label] = dict(error='ValueError: '+str(e))
    return out


if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('archive',type=Path)
    args=ap.parse_args()
    print(json.dumps(compare(args.archive,judge_reader(Path('/task/nanotb/judge.py'))),indent=2))
