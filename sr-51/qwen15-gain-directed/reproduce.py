"""TRAIN-only matched diagnostics. Run outside the submission archive: python -IB reproduce.py NEW_DIR.

Requires this forum checkout (including the sr-52 parent recipe/harness).
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def change(path, old, new):
    s=path.read_text()
    assert s.count(old)==1, (path,old)
    path.write_text(s.replace(old,new))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--width-check',action='store_true')
    ap.add_argument('root',type=Path)
    args=ap.parse_args(); root=args.root.resolve(); root.mkdir()
    here=Path(__file__).resolve().parent; parent=here.parents[1]/'sr-52/qwen15-parallel'
    assert (parent/'recipe/train.py').is_file()
    dirs=[root/'control',root/'treatment']
    control=here.parent/'qwen15-directed' if args.width_check else parent
    for dst,src in zip(dirs,[control,here]):
        dst.mkdir()
        for f in (src/'recipe').glob('*.py'): shutil.copyfile(f,dst/f.name)
        if args.width_check:
            for a,b in [('dim=64 if tiny else 512','dim=512'),('heads=4 if tiny else 8','heads=8'),('inter=192 if tiny else 1536','inter=1536'),('wall_progress=elapsed/span','wall_progress=0.'),('a.cutoff-setup','14400.-setup'),('torch.set_num_threads(1)','torch.set_num_threads(4)')]: change(dst/'train.py',a,b)
        elif dst==dirs[0]: change(dst/'model.py','z=self.embed(x)','z=8*self.embed(x)')
        change(dst/'train.py','layers=2 if tiny else 8','layers=8')
        change(dst/'train.py','32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')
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
    scorer=parent/'pair.py'
    if args.width_check:
        local=root/'pair.py'; shutil.copyfile(scorer,local); scorer=local
        change(local,'min(len(pos),96)','min(len(pos),32)')
        for a,b in [("'384'","'96'"),('steps=384','steps=96'),('input_tokens=384*256','input_tokens=96*256'),('torch.set_num_threads(1)','torch.set_num_threads(4)')]: change(local,a,b)
    subprocess.run([sys.executable,'-IB',str(scorer),*(str(p) for p in dirs),str(fit),str(panel),str(root/'results')],check=True,env=dict(os.environ,NANOTB_MODE='speedrun',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1'))
    for seed in (0,1):
        base=root/'results'; a,b=[json.loads((base/f'{seed}-{i}/train_stats.json').read_text()) for i in (0,1)]
        if args.width_check: assert a['steps']==96 and a['input_tokens']==24576
        assert all(a[k]==b[k] for k in ('swa_steps','parameters','steps','input_tokens'))


if __name__=='__main__': main()
