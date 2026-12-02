"""Two opposing orders; every setup gets a fresh process and output directory."""
import json
import os
from pathlib import Path
import subprocess
import sys

here = Path(__file__).resolve().parent
arms = [here.parents[1]/'sr-53/system-body-token', here.parent/'system-role-worker/recipe']
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
           RAYON_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONDONTWRITEBYTECODE='1')
ref = None
for pair, order in enumerate(((0, 1), (1, 0))):
    for arm in order:
        print(f'start pair={pair} arm={arm}', flush=True)
        out = subprocess.check_output([sys.executable, '-IB', str(here/'group.py'), str(arms[arm])],
                                      text=True, env=env)
        row, = [json.loads(s[7:]) for s in out.splitlines() if s.startswith('RESULT ')]
        key = (row['product'], row['tokens'])
        if ref is None:
            ref = key
        assert key == ref
        print(json.dumps(dict(pair=pair, arm=arm, **row)), flush=True)
