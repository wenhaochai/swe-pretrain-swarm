"""Local TRAIN-only 4K vocabulary transfer, matching both tokenizers within seed."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

p=argparse.ArgumentParser(description=__doc__)
for key in ('parent','data','panel','output'): p.add_argument(key,type=Path)
a=p.parse_args(); here=Path(__file__).resolve().parent; root=a.output.resolve(); root.mkdir()
env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1')
for j,source in enumerate((a.parent,here/'recipe')):
    arm=root/f'code{j}'; arm.mkdir()
    for name in ('model.py','codec.py','data.py'): shutil.copyfile(source/name,arm/name)
    s=(source/'train.py').read_text()
    for before,after in [('vocab=1024 if tiny','vocab=4096 if tiny'),('8 if tiny else 1024,a.seed','128 if tiny else 1024,a.seed'),('slice_toks=512 if tiny else 2048','slice_toks=2048')]:
        assert s.count(before)==1; s=s.replace(before,after)
    (arm/'train.py').write_text(s)
checks=[]
for seed in (0,1):
    stats=[]; configs=[]; toks=[]
    for j in (0,1):
        ck=root/f'{seed}-{j}'
        with (root/f'{seed}-{j}.log').open('x') as f:
            subprocess.run([sys.executable,'-IB',str(root/f'code{j}'/'train.py'),'--smoke','--steps','384','--data',str(a.data),'--out',str(ck),'--seed',str(seed)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
        c=json.loads((ck/'config.json').read_text()); t=json.loads((ck/'train_stats.json').read_text()); stats.append(t); configs.append(c); toks.append((ck/'tokenizer.json').read_bytes())
        assert c['layers']==2 and c['context']==128 and c['dim']==64 and t['steps']==384 and t['input_tokens']==98304
        print(f"seed={seed} arm={j} vocab={c['vocab']} trained",flush=True)
    assert toks[0]==toks[1] and configs[0]==configs[1] and stats[0]['swa_steps']==stats[1]['swa_steps']
    checks.append(dict(seed=seed,rows=configs[0]['vocab'],tokenizers_identical=True,updates=384,input_tokens=98304))
(root/'checks.json').write_text(json.dumps(checks,indent=2)+'\n')
subprocess.run([sys.executable,'-IB',str(here/'all_targets.py'),str(root/'code0'),str(root/'code1'),str(root),str(a.panel),str(root/'results.json')],env=env,check=True)
