"""Build the flat judge source tree from pinned git objects. No data dependencies."""
import subprocess
import sys
from pathlib import Path

repo, dest = map(Path, sys.argv[1:])
dest.mkdir()  # never overlay an existing tree
pilot = 'sr-53/inkling-dkv-pilot/'
step = '8ad2a15eb'

def blob(rev, path):
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{rev}:{path}'])

def replace(data, old, new):
    assert data.count(old) == 1, old
    return data.replace(old, new)

for name in ('model.py', 'optim.py', 'rank_guard.py', 'paired_ce.py', 'indexed_ce.py', 'interior_gpu_gate.py', 'interior_oracle.py'):
    (dest/name).write_bytes(blob(step, pilot+name))
(dest/'parent_model.py').write_bytes(blob('03a1fddc8', pilot+'model.py'))
gate = blob(step, 'sr-53/inkling-drel-gate/gate.py')
gate = replace(gate, b"sys.path.insert(0,str(here.parent/'inkling-dkv-pilot'))", b'sys.path.insert(0,str(here))')
(dest/'gate.py').write_bytes(gate)
train = blob(step, 'sr-53/inkling-drel-step/train_drel.py')
train = replace(train, b"sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'inkling-drel-gate'))\n", b'')
train = replace(train, b"'--parent-model',type=Path,required=True", b"'--parent-model',type=Path,default=Path(__file__).resolve().with_name('parent_model.py')")
(dest/'train.py').write_bytes(train)
