import json,os,subprocess,sys
from pathlib import Path
src=Path(__file__).resolve().with_name('phase.py');env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');rows=[]
for seed,order in [(5387,['group','direct']),(5388,['direct','group'])]:
    pair=[]
    for arm in order:
        r=json.loads(subprocess.check_output([sys.executable,'-I','-B',str(src),arm,str(seed)],env=env,text=True));print(json.dumps(r),flush=True);pair.append(r)
    assert pair[0]['sha']==pair[1]['sha'] and pair[0]['matrices']==pair[1]['matrices']==208;rows+=pair
assert len(rows)==4
