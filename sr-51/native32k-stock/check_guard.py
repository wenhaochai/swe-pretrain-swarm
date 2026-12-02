"""Use dummy paths only; verify Python open is rejected before touching a dev file."""
from pathlib import Path
import os
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from train import guard_dev_opens,load_tokens
import numpy as np

with tempfile.TemporaryDirectory() as d:
    root=Path(d);train=root/'train';train.mkdir();dev=root/'dev';dev.mkdir()
    np.array([128000,128001],dtype=np.uint32).tofile(train/'tokens.bin');np.save(train/'offsets.npy',[[0,2]])
    (root/'alias').symlink_to(dev,target_is_directory=True);guard_dev_opens(root)
    assert list(load_tokens(train))==[128000,128001]
    for path,op in [(dev/'absent',open),(root/'alias/absent',lambda p:os.open(bytes(p),os.O_RDONLY)),(dev/'absent.npy',np.load)]:
        try:op(path)
        except PermissionError as e:assert 'forbidden during training' in str(e)
        else:raise AssertionError(path)
print('TRAIN mmap and offsets passed; normal, aliased and numpy opens denied on synthetic paths')
