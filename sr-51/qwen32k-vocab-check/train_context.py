"""Preregistered training context ablation. Args: V32768 check root, panel, NEW_DIR."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def change(p,old,new):
    s=p.read_text(); assert s.count(old)==1,old; p.write_text(s.replace(old,new))


def main():
    prior,panel,out=map(lambda p:Path(p).resolve(),sys.argv[1:]); out.mkdir()
    dirs=[out/'split',out/'joined']
    for d in dirs:
        shutil.copytree(prior/'directed',d,ignore=shutil.ignore_patterns('__pycache__'))
        p=d/'train.py'; change(p,'T,B=(128,2)','T,B=(256,1)'); change(p,'context=128 if tiny','context=1024 if tiny')
        change(p,'    while True:\n        clock.start()',"    import hashlib\n    batch_hash=hashlib.sha256()\n    while True:\n        clock.start()")
        change(p,'        # Short fixed-step',"        for v in (rows,picks): batch_hash.update(v.numpy().tobytes())\n        # Short fixed-step");change(p,'stats=dict(seed=a.seed','stats=dict(batch_sha256=batch_hash.hexdigest(),seed=a.seed')
        if d==dirs[0]: change(d/'model.py','self.hidden(rows[:,:T])[batch,picks]','self.hidden(rows[:,:T].reshape(-1,128)).reshape(rows.size(0),T,-1)[batch,picks]')
    pair=out/'pair.py';shutil.copyfile(prior/'paired.py',pair)    # A causal prefix and selected-row projection avoid 128 MiB of unused logits per window.
    change(pair,'for k,net in enumerate(nets): sums[k]+=bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()', 'with torch.inference_mode():\n                    for k,net in enumerate(nets): sums[k]+=bpb._bits_of(net.net.head(net.net.hidden(x[:,:int(j[-1])+1])[0,j]),x[0,j+1]).sum()')
    subprocess.run([sys.executable,'-IB',str(pair),*map(str,dirs),str(prior/'fixture'),str(panel),str(out/'results')],check=True,env=dict(os.environ,NANOTB_MODE='speedrun',CUDA_VISIBLE_DEVICES='',RAYON_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1'))
    for seed in (0,1):
        a,b=[json.loads((out/'results'/f'{seed}-{k}/train_stats.json').read_text()) for k in (0,1)];assert all(a[k]==b[k] for k in ('seed','steps','input_tokens','parameters','swa_steps','batch_sha256')) and a['steps']==192


if __name__=='__main__': main()
