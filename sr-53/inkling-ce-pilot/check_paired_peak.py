"""Replicate production-geometry CPU head peaks in independent, order-balanced processes."""
import json,os,subprocess,sys
from pathlib import Path

probe=Path(__file__).resolve().with_name('check_lifetime.py')
env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
for order in [('reference','combined'),('combined','reference')]:
    peaks={}
    for arm in order:
        row=json.loads(subprocess.check_output([sys.executable,'-I','-B',str(probe),arm],env=env,text=True));assert row['arm']==arm
        print(json.dumps(row),flush=True);peaks[arm]=row['current_peak_MiB']['backward'][1]
    print('reference minus combined peak MiB:',peaks['reference']-peaks['combined'],flush=True)
