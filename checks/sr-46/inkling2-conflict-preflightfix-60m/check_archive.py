"""Run with python -IB check_archive.py NEW.tar.gz CONFLICT.tar.gz FIXED_MACRO.tar.gz."""
import hashlib
import json
import sys
import tarfile
from pathlib import Path


def members(path):
    with tarfile.open(path, 'r:gz') as tar:
        files = tar.getmembers()
        assert len(files) == len({f.name for f in files}) == 10
        assert all(f.isfile() and Path(f.name).name == f.name for f in files)
        return {f.name: tar.extractfile(f).read() for f in files}


if __name__ == '__main__':
    assert not sys.flags.optimize
    src = Path(__file__).resolve().parents[3] / 'sr-46/inkling2-conflict-preflightfix-60m'
    new_path, old_path, macro_path = map(Path, sys.argv[1:])
    old_hash = '6173ac873e7fb434fd4c902f025a7368e8198aa86b9229837fc06224084285e2'
    macro_hash = '228458919951da0d1cd556d76372f9aafc13966846d1af84b8fc664225313b82'
    for path, digest in ((new_path, json.loads((src / 'attempt.json').read_bytes())['submission_sha256']),
                         (old_path, old_hash), (macro_path, macro_hash)):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    new, old, macro = map(members, (new_path, old_path, macro_path))
    assert new.keys() == old.keys() == macro.keys() and list(new) == sorted(new)
    assert all((src / name).read_bytes() == payload for name, payload in new.items())
    assert {n for n in new if new[n] != old[n]} == {'train.py'}
    key = b'B_loc={B_loc}xT={T_final}'
    assert old['train.py'].count(key) == 1 and old['train.py'].replace(key, b'T={T_final}') == new['train.py']
    assert {n for n in new if new[n] != macro[n]} == {'budget.json', 'model.py'}
    print('Ten archive members match source. Only the preflight log differs from conflict; only model.py and budget.json differ from repaired macro.')
