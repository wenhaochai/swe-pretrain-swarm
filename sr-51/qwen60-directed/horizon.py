"""Recreate the matched 12-block/1536-update CPU check. Takes a new output directory."""
import gzip
import json

import numpy as np
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    root=Path(sys.argv[1]).resolve(); root.mkdir()
    here=Path(__file__).resolve().parent; parent=here.parents[1]/'sr-52/qwen15-parallel'
    fit=root/'fixture'; tr=fit/'train'; tr.mkdir(parents=True)
    src=Path('/data/train'); (fit/'tokenizer').symlink_to('/data/tokenizer'); (tr/'tokens.bin').symlink_to(src/'tokens.bin')
    np.save(tr/'offsets.npy',np.load(src/'offsets.npy',allow_pickle=False)[:16]); panel=root/'panel'; panel.mkdir()
    repos=set(); indices=[]
    with gzip.open(src/'sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            if 16<=i<600: continue
            row=json.loads(line); repo=row.get('repo_key') or row.get('repo')
            if i<16: repos.add(repo); continue
            if repo and repo not in repos: repos.add(repo); indices.append(i)
            if len(indices)==24: break
    assert len(indices)==24; np.save(panel/'eval_ids.npy',indices)
    dirs=[root/'control',root/'directed']
    for dst in dirs:
        shutil.copytree(here/'recipe',dst,ignore=shutil.ignore_patterns('__pycache__')); p=dst/'train.py'; s=p.read_text()
        assert s.count('32768 if tiny else 41_943_040')==1
        s=s.replace('32768 if tiny else 41_943_040','524288 if tiny else 41_943_040')
        if dst==dirs[0]:
            a=s.index('    if rank==0:\n        from count_init'); b=s.index('    # DDP init broadcasts',a); s=s[:a]+s[b:]
        p.write_text(s)
    base=(parent/'pair.py').read_text(); assert base.count('384')==3
    pilot=root/'pair1536.py'; pilot.write_text(base.replace('384','1536'))
    subprocess.run([sys.executable,'-IB',str(pilot),*map(str,dirs),str(root/'fixture'),str(root/'panel'),str(root/'results')],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1'),check=True)
    for seed in (0,1):
        a,b=[json.loads((root/'results'/f'{seed}-{k}'/'train_stats.json').read_text()) for k in (0,1)]
        assert all(a[k]==b[k] for k in ('steps','swa_steps','input_tokens','parameters')) and a['steps']==1536


if __name__=='__main__': main()
