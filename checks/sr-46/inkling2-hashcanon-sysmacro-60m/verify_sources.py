"""Check candidate against local Git objects, pinned archives and a saved file inventory. No extraction/network."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

TESTS = Path(__file__).resolve().parent
WS = TESTS.parent
CAND = WS / 'inkling2-sysmacro-hashcanon46'
SOURCES = {
    'job5': ('inkling2-hydra-sysmacro46', 'inkling2-hydra-sysmacro-60m', '8b500a6eeb103e14f427317a4de2133781626f57', '90b8cc535eefa0595e1bece19d7c65835f1ea0f1331b57912419b990b921f8b5'),
    'donor': ('inkling2-canon-d-candidate', 'inkling2-canon-d-60m', 'e7e3bb284d8a29c53520492b9c21d99c8750e16c', 'a96664ca7603c4ae8b6997910918f488fc5ee6b435bc538943c05bad26518fb1'),
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def git(*args):
    return subprocess.check_output(['git', '-C', str(WS / 'forum'), *args])


def check():
    inventory = {}
    for tag, (folder, name, rev, pin) in SOURCES.items():
        archive = WS / (name + '.tar.gz'); raw = archive.read_bytes(); assert sha(raw) == pin
        prefix = rev + ':sr-46/' + name
        assert json.loads(git('show', prefix + '/attempt.json'))['submission_sha256'] == pin
        files = {}
        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz') as tar:
            for f in tar:
                assert f.isfile() and Path(f.name).name == f.name and f.name not in files
                local = (WS / folder / f.name).read_bytes()
                assert tar.extractfile(f).read() == local == git('show', prefix + '/' + f.name), f.name
                files[f.name] = sha(local)
        assert set(files) | {'attempt.json'} == set(git('ls-tree', '--name-only', prefix).decode().splitlines())
        inventory[tag] = dict(directory=str(WS / folder), archive=str(archive), archive_sha256=pin, git_tree=prefix, files=files)
    base = inventory['job5']['files']; donor = inventory['donor']['files']
    paths = sorted(CAND.iterdir()); assert all(p.is_file() and not p.is_symlink() for p in paths)
    assert {p.name for p in paths} == set(base) | {'canon_d.py'}
    candidate = {}
    for p in paths:
        digest = sha(p.read_bytes())
        if p.name == 'canon_d.py':
            origin = 'unchanged donor'; assert digest == donor[p.name]
        elif p.name in ('model.py', 'train.py'):
            origin = 'job5 with Canon-D integration'; assert digest not in (base[p.name], donor[p.name])
        else:
            origin = 'unchanged job5'; assert digest == base[p.name]
        candidate[p.name] = dict(bytes=p.stat().st_size, sha256=digest, origin=origin)
    inventory['candidate'] = dict(directory=str(CAND), files=candidate)
    return inventory


if __name__ == '__main__':
    inventory = check()
    assert inventory == json.loads((TESTS / 'source_inventory.json').read_text())
    print('PASS: both pinned archives, Git blobs, source directories and all 11 production files match.')
