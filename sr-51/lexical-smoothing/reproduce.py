"""Run after qwen32k-vocab-check/reproduce.py: python -IB reproduce.py PRIOR PANEL NEW_DIR."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    prior,panel,out=map(lambda p:Path(p).resolve(),sys.argv[1:]); out.mkdir()
    ref=prior/'directed'; sm=out/'smoothed'; shutil.copytree(ref,sm,ignore=shutil.ignore_patterns('__pycache__'))
    here=Path(__file__).resolve().parent
    assert (ref/'count_init.py').read_bytes()==(here.parent/'qwen15-directed/recipe/count_init.py').read_bytes()
    shutil.copyfile(here/'recipe/count_init.py',sm/'count_init.py')
    # Reuse the alpha=1 checkpoints, but score them again on exactly the same draws.
    s=(prior/'paired.py').read_text(); old="; subprocess.run([sys.executable,'-IB'";assert s.count(old)==1
    s=s.replace(old,"\n            if code==a.control:\n                dst.symlink_to(Path(os.environ['FROZEN_INIT'])/f'{seed}-1',target_is_directory=True)\n            else:\n                subprocess.run([sys.executable,'-IB'")
    pair=out/'pair.py'; pair.write_text(s); base=out/'results'
    subprocess.run([sys.executable,'-IB',str(pair),str(ref),str(sm),str(prior/'fixture'),str(panel),str(base)],env=dict(os.environ,FROZEN_INIT=str(prior/'results'),NANOTB_MODE='speedrun',CUDA_VISIBLE_DEVICES='',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),check=True)
    orig=json.loads((prior/'results/results.json').read_text()); results=json.loads((base/'results.json').read_text())
    for seed in (0,1):
        a,b=[json.loads((base/f'{seed}-{i}/train_stats.json').read_text()) for i in (0,1)];assert all(a[k]==b[k] for k in ('seed','steps','input_tokens','parameters','swa_steps')) and a['steps']==192
        assert abs(results[seed]['bpb'][0]-orig[seed]['bpb'][1])<1e-5


if __name__=='__main__': main()
