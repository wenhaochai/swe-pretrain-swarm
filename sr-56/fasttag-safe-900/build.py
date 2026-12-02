"""Materialize only the pinned source payload; requires a fresh destination directory."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

repo, frozen, dest = (Path(s).resolve() for s in sys.argv[1:])
here=Path(__file__).resolve().parent
sha=lambda b: hashlib.sha256(b).hexdigest()
assert sha(frozen.read_bytes())=='3f7e088136096859e694f4d784d4ec7e09dd4b6eecc423d9e3e789520df95db0'
allow={f+'.py' for f in ('atomic_tagger','cuda_kernels','fit_pointer','model','optim_zero1','pointer','train','triton_kernels')}
dest.mkdir()
with tarfile.open(frozen) as t:
    for m in t:
        name=m.name.removeprefix('./');assert name in allow and m.isfile();allow.remove(name)
        (dest/name).write_bytes(t.extractfile(m).read())
assert not allow
for line in (here/'pins.txt').read_text().splitlines():
    rev,path=line.split();raw=subprocess.check_output(['git','-C',str(repo),'show',rev+':'+path]);subprocess.run(['git','apply','-'],input=raw,cwd=dest,check=True)
print(json.dumps({p.name:sha(p.read_bytes()) for p in sorted(dest.glob('*.py'))},indent=2))
