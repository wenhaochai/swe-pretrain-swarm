"""Materialize a fresh v2 control or argument-only trainer after checking source hashes."""
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent/'dataref-prefix-15m'))
from build import ELIG, PARTIAL

ref, out = map(Path, sys.argv[1:3]); arm = sys.argv[3]
assert arm in ('control', 'partial')
manifest = json.loads((here/'reference.json').read_text())
assert set(manifest) == {p.name for p in ref.glob('*.py')} | {'budget.json'}
source = {n:(ref/n).read_bytes() for n in manifest}
assert all(hashlib.sha256(b).hexdigest() == manifest[n] for n,b in source.items())
wall = b'"--target_train_wall", type=float, default=3490.0'; train = source['train.py']; assert train.count(wall) == 1
train = train.replace(wall,wall.replace(b'3490.0', b'790.0'))
if arm == 'partial':
    assert train.count(ELIG.encode()) == 1
    train = train.replace(ELIG.encode(), PARTIAL.encode())
source['train.py'] = train
out.mkdir(exist_ok=False)
for n,b in source.items(): (out/n).write_bytes(b)
