"""Two counterbalanced pairs of fresh eight-rank setup runs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parent / 'full-role-setup/recipe'
BASE = '721aa19190f015864e236e4941b052ee524ae2b9'
CAND = '3332e5e8ba643c9320d2018e32c47dd12baf0fa5'


def main():
    with tempfile.TemporaryDirectory() as tmp:
        parent = Path(tmp)
        for p in RECIPE.glob('*.py'):
            rel = 'sr-54/full-role-setup/recipe/' + p.name
            def source(rev):
                return subprocess.check_output(['git','-C', str(HERE),'show',rev+':'+rel])
            assert p.read_bytes() == source(CAND), p.name
            if p.name != 'fit_chunks.py':
                (parent / p.name).write_bytes(source(BASE))
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
                   OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
        reference = None
        for pair, order in enumerate(((parent, RECIPE),(RECIPE,parent))):
            for arm in order:
                output = subprocess.check_output([sys.executable,'-IB',str(HERE/'group.py'),str(arm)],env=env,text=True)
                row, = [json.loads(s[7:]) for s in output.splitlines() if s.startswith('RESULT ')]
                key = row['product'], row['tokens']
                if reference is None: reference = key
                assert reference == key, 'setup product mismatch'
                print(json.dumps(dict(pair=pair,arm='list' if arm==parent else 'stream',**row)),flush=True)


if __name__ == '__main__':
    main()
