"""Replay the original sysmacro tests and trusted kernel tests against the staged modules.
Usage: python -IB test_inherited.py [macro|kernel]. Kernel mode uses CPU Triton interpretation.
"""
import hashlib
import os
from pathlib import Path
import runpy
import sys
import unittest

ws = Path(__file__).resolve().parents[1]
stage = ws / 'inkling2-sysmacro-hashcanon46'
mode, = sys.argv[1:]
assert mode in ('macro', 'kernel')
os.environ.update(CUDA_VISIBLE_DEVICES='', TRITON_INTERPRET=str(int(mode == 'kernel')),
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
sys.path.insert(0, str(stage))
import torch
torch.set_num_threads(1)
import train, canon_d, model
assert all(Path(m.__file__).parent == stage for m in (train, canon_d, model))
if mode == 'macro':
    script = ws / 'inkling2-hydra-sysmacro46-tests/test_sysmacro.py'
    assert hashlib.sha256(script.read_bytes()).hexdigest() == '9fac6fc19e8a5365c45e8858c5c4e114cd25d3d70c686de1974e0f78cca15a61'
    tests = runpy.run_path(str(script))
    assert tests['T'] is train and tests['M'] is model
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(tests['SysMacro'])
    sys.exit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
else:
    script = ws / 'inkling2-canon-d-candidate/test_canon_d.py'
    assert hashlib.sha256(script.read_bytes()).hexdigest() == '94cbb336cbd08e918823f75860ea418e9d518d3b7b1bd700eedaa6c05fd5a90f'
    # Interpreter branch runs only the math/reference comparisons, not donor's obsolete 3x optimizer test.
    runpy.run_path(str(script), run_name='__main__')
