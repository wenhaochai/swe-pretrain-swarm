"""CPU TRAIN-only ablation. Usage: python -IB reproduce.py NEW_DIR ORIGINAL_PANEL_DIR."""
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def edit(path,changes):
    s=path.read_text()
    for old,new in changes:
        assert s.count(old)==1,old
        s=s.replace(old,new)
    path.write_text(s)


def main():
    root,panel=map(lambda x:Path(x).resolve(),sys.argv[1:]); root.mkdir()
    src=Path('/data/train'); ids=set(np.load(panel/'eval_ids.npy',allow_pickle=False).tolist()); assert len(ids)==24
    repos=set(); tasks=set(); candidates=[]; fit_ids=[]
    with gzip.open(src/'sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            row=json.loads(line); r=row.get('repo_key') or row.get('repo'); t=row['instance_id']
            if i in ids: repos.add(r); tasks.add(t)
            elif r and t: candidates.append((i,r,t))
            if i>=max(ids) and len(candidates)>=1024:
                fit_ids=[j for j,r,t in candidates if r not in repos and t not in tasks][:1024]
                if len(fit_ids)==1024: break
    assert len(fit_ids)==1024 and not ids.intersection(fit_ids)
    fit=root/'fixture'; tr=fit/'train'; tr.mkdir(parents=True); (fit/'tokenizer').symlink_to('/data/tokenizer'); (tr/'tokens.bin').symlink_to(src/'tokens.bin'); np.save(tr/'offsets.npy',np.load(src/'offsets.npy',allow_pickle=False)[fit_ids])
    here=Path(__file__).resolve().parent; parent=here.parents[1]/'sr-52/qwen15-parallel'; dirs=[root/'ordinary',root/'directed']
    for source,d in zip([parent,here.parent/'qwen15-directed'],dirs):
        d.mkdir()
        for f in (source/'recipe').glob('*.py'): shutil.copyfile(f,d/f.name)
        edit(d/'train.py', [('vocab=1024 if tiny else 32768','vocab=32768'),('dim=64 if tiny else 512','dim=128'),('heads=4 if tiny else 8','heads=2'),('inter=192 if tiny else 1536','inter=384'),('layers=2 if tiny else 8','layers=4'),('8 if tiny else 1024','1024'),('512 if tiny else 2048','2048'),('4 if tiny else 8)','8)'),('32768 if tiny else 8_388_608','4194304'),('wall_progress=elapsed/span','wall_progress=0.'),('a.cutoff-setup','14400.-setup'),('torch.set_num_threads(1)','torch.set_num_threads(4)')])
    scorer=root/'paired.py'; shutil.copyfile(parent/'pair.py',scorer)
    edit(scorer,[("'384'","'192'"),('steps=384','steps=192'),('input_tokens=384*256','input_tokens=192*256'),('min(len(pos),96)','min(len(pos),32)'),('torch.set_num_threads(1)','torch.set_num_threads(4)')])
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NANOTB_MODE='speedrun',RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'); base=root/'results'
    subprocess.run([sys.executable,'-IB',str(scorer),*map(str,dirs),str(fit),str(panel),str(base)],env=env,check=True)
    for seed in (0,1):
        a,b=[json.loads((base/f'{seed}-{i}'/'train_stats.json').read_text()) for i in (0,1)]; assert all(a[k]==b[k] for k in ('seed','steps','swa_steps','parameters','input_tokens')) and a['steps']==192
        cfg=[json.loads((base/f'{seed}-{i}'/'config.json').read_text()) for i in (0,1)]; assert cfg[0]==cfg[1]; print('seed/vocab:',seed,cfg[0]['vocab'])


if __name__=='__main__': main()
