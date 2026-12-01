"""Complete the unit-gain initializer contrast after reproduce.py --width-check PRIOR.

python -IB width_init.py PRIOR NEW_OUTPUT. Reuse the frozen directed arm only.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    prior,out=map(lambda x:Path(x).resolve(),sys.argv[1:]); out.mkdir()
    adj=prior/'control'; plain=out/'ordinary'; plain.mkdir()
    for f in adj.glob('*.py'): shutil.copyfile(f,plain/f.name)
    p=plain/'train.py'; s=p.read_text(); a=s.index('    if rank==0:\n        from count_init'); b=s.index('    model=DDP',a); p.write_text(s[:a]+s[b:])
    # Keep seed, scheduler, architecture, data and score target RNG exactly as before.
    s=(prior/'pair.py').read_text(); old="; subprocess.run([sys.executable,'-IB'"; assert s.count(old)==1
    s=s.replace(old,"\n            if code==a.treatment:\n                dst.symlink_to(Path(os.environ['FROZEN_WIDTH'])/f'{seed}-0',target_is_directory=True)\n            else:\n                subprocess.run([sys.executable,'-IB'")
    pair=out/'paired.py'; pair.write_text(s)
    subprocess.run([sys.executable,'-IB',str(pair),str(plain),str(adj),str(prior/'fixture'),str(prior/'panel'),str(out/'results')],env=dict(os.environ,FROZEN_WIDTH=str(prior/'results'),CUDA_VISIBLE_DEVICES='',NANOTB_MODE='speedrun',RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),check=True)
    root=out/'results'; orig=json.loads((prior/'results/results.json').read_text()); result=json.loads((root/'results.json').read_text())
    for seed in (0,1):
        aa,bb=[json.loads((root/f'{seed}-{i}/train_stats.json').read_text()) for i in (0,1)]
        assert all(aa[k]==bb[k] for k in ('seed','steps','swa_steps','input_tokens','parameters')) and aa['steps']==96
        assert abs(orig[seed]['bpb'][0]-result[seed]['bpb'][1])<1e-8


if __name__=='__main__': main()
