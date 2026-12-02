import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

here=Path(__file__).resolve().parent
os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
         RAYON_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
with tempfile.TemporaryDirectory() as tmp:
    rows=[]; fits=[]
    for i,recipe in enumerate((here.parents[1]/'sr-53/system-body-token',here.parent/'system-role-worker/recipe')):
        path=Path(tmp)/f'{i}.json'
        out=subprocess.check_output([sys.executable,'-IB',str(here/'arm.py'),str(recipe),str(path)],env=env,text=True)
        row,=[json.loads(s[7:]) for s in out.splitlines() if s.startswith('RESULT ')]
        print(json.dumps(dict(arm=i,**row)),flush=True); fits.append(path.read_bytes()); rows.append(row)
    assert fits[0]==fits[1] and {k:v for k,v in rows[0].items() if k!='live'}=={k:v for k,v in rows[1].items() if k!='live'}
