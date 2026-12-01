"""Alternate exact parent and staged recipe, isolating their imports in fresh Python processes."""
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

here=Path(__file__).resolve().parent
arms=[here.parents[1]/'sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s',here.parent/'source-decode/recipe']
ref=None; times=[[],[]]
for pair in range(4):
    for j in (pair%2,1-pair%2):
        output=subprocess.check_output([sys.executable,'-I',str(here/'group.py'),str(arms[j])],text=True,
                              env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='2'))
        row=json.loads(next(s[7:] for s in output.splitlines() if s.startswith('RESULT ')))
        key=(row['product'],row['tokens']); ref=key if ref is None else ref; assert key==ref
        times[j].append(row['wall']); print('pair',pair,'arm',j,'tokens',row['tokens'],'wall',row['wall'],
                                            'fit',row['fit'],'retok',row['retok'],flush=True)
print('exact products; slowest rank seconds',list(map(statistics.median,times)),
      'paired speed ratio',statistics.median(a/b for a,b in zip(*times)),
      'wins',sum(a>b for a,b in zip(*times)),flush=True)
