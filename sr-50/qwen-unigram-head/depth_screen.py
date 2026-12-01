"""Run the local eight-block CPU screen without changing either production recipe."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

p=argparse.ArgumentParser(description=__doc__)
for k in ('parent','data','panel','output'): p.add_argument(k,type=Path)
a=p.parse_args(); here=Path(__file__).resolve().parent; root=a.output.resolve(); root.mkdir()
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1')
for j,source in enumerate((a.parent,here/'recipe')):
    arm=root/f'code{j}'; arm.mkdir()
    for name in ('model.py','codec.py','data.py'): shutil.copyfile(source/name,arm/name)
    s=(source/'train.py').read_text(); key='layers=2 if tiny else 8'; assert s.count(key)==1
    (arm/'train.py').write_text(s.replace(key,'layers=8'))
for seed in (0,1):
    stats=[]
    for j in (0,1):
        ck=root/f'{seed}-{j}'
        with (root/f'{seed}-{j}.log').open('x') as f:
            subprocess.run([sys.executable,'-IB',str(root/f'code{j}'/'train.py'),'--smoke','--steps','384','--data',str(a.data),'--out',str(ck),'--seed',str(seed)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        c=json.loads((ck/'config.json').read_text()); t=json.loads((ck/'train_stats.json').read_text()); stats.append(t)
        assert c['layers']==8 and c['context']==128 and c['dim']==64 and t['steps']==384 and t['input_tokens']==98304
        print(f'seed={seed} arm={j} trained',flush=True)
    assert stats[0]['swa_steps']==stats[1]['swa_steps']
subprocess.run([sys.executable,'-IB',str(here/'all_targets.py'),str(root/'code0'),str(root/'code1'),str(root),str(a.panel),str(root/'results.json')],env=env,check=True)
