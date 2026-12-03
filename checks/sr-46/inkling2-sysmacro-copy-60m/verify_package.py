"""Read-only verification of both archives and all member bytes; no extraction."""
import difflib
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parent
WS = ROOT.parent
BASE = 'inkling2-hydra-sysmacro-60m'
TREE = '8b500a6eeb103e14f427317a4de2133781626f57:sr-46/' + BASE
ARCHIVE = WS / 'inkling2-sysmacro-copy-60m.tar.gz'
CAND = WS / 'inkling2-sysmacro-copy46'
PIN = '60d8bdd65baa1d06ce647319d5fc44ff7a0340afb4a6680805f5c2eb2c7dd661'
sha = lambda data: hashlib.sha256(data).hexdigest()

def git(*args):
    return subprocess.check_output(['git', '-C', str(WS/'forum'), *args])

def members(path):
    with tarfile.open(path, 'r:gz') as t:
        names = t.getnames()
        assert len(names) == len(set(names)) == 10 and names == sorted(names)
        assert all(m.isfile() and Path(m.name).name == m.name for m in t)
        return {n:t.extractfile(n).read() for n in names}

if __name__ == '__main__':
    assert __debug__
    bp = WS/(BASE+'.tar.gz'); base = members(bp); cand = members(ARCHIVE)
    assert sha(bp.read_bytes()) == json.loads(git('show', TREE+'/attempt.json'))['submission_sha256'] == '90b8cc535eefa0595e1bece19d7c65835f1ea0f1331b57912419b990b921f8b5'
    assert sha(ARCHIVE.read_bytes()) == PIN and ARCHIVE.stat().st_size == 73608
    assert sha((WS/'hydra-causalcopy46/vector.py').read_bytes()) == '5571534f7c34892a014a56254283f67e130a9d9fe5f7ed183731c4676410f1e6'
    assert set(base) | {'attempt.json'} == set(git('ls-tree','--name-only',TREE).decode().splitlines())
    assert set(base) == set(cand) == {p.name for p in CAND.iterdir()}
    delta = []; inventory = {}
    for n in base:
        assert base[n] == git('show',TREE+'/'+n) == (WS/'inkling2-hydra-sysmacro46'/n).read_bytes()
        assert not (CAND/n).is_symlink() and cand[n] == (CAND/n).read_bytes()
        changed = base[n] != cand[n]
        assert changed == (n in ('model.py','budget.json'))
        inventory[n] = {'base_sha256':sha(base[n]),'sha256':sha(cand[n]),'base_bytes':len(base[n]),'bytes':len(cand[n])}
        if changed:
            delta.extend(difflib.unified_diff(base[n].decode().splitlines(True),cand[n].decode().splitlines(True),'a/'+n,'b/'+n))
    assert ''.join(delta) == (ROOT/'candidate.patch').read_text()
    print(json.dumps({'archive':str(ARCHIVE),'sha256':PIN,'base':TREE,'members':inventory},indent=2))
