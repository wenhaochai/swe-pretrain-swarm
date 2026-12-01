"""python -I equal_steps.py parent_recipe new_output_root; CPU scratch-only."""
import os
from pathlib import Path
import re
import subprocess
import sys

import torch

parent, out = map(Path, sys.argv[1:])
out.mkdir(exist_ok=False)
common = '--data /data --seed 0 --max_steps 16 --batch 2 --seq_len 256 --hidden 64 --heads 4 --kv_heads 4 --layers 2 --mlp_dim 128 --target_vocab 1024 --tok_fit_docs 20 --tok_fit_slice_toks 512 --tok_fit_max_mb 1 --prog_3stage 0 --compile 0 --ctx_warmup 64 --window_schedule 128,-1 --ptr_enable 0 --ema_enable 0 --dyn_eval 0 --log_every 1'.split()
# Limit fork count and BLAS/Rayon parallelism symmetrically; run arms sequentially.
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', RAYON_NUM_THREADS='2', CUDA_VISIBLE_DEVICES='')
curves = []
for i, recipe in enumerate((parent, Path(__file__).resolve().parent/'recipe')):
    path = out/str(i)
    log = out/f'{i}.log'
    with log.open('w') as f:
        subprocess.run([sys.executable,'-I',str(recipe/'train.py'),*common,'--out',str(path)],
                       env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    rows = re.findall(r'^step=\s*(\d+).*?step_s=([.0-9]+)s .*?loss=([.0-9]+)',log.read_text(),re.M)
    assert len(rows)==16, log
    curves.append([r[-1] for r in rows])
    print(i,'reported steps/s',1/float(rows[-1][1]),'last CE',rows[-1][-1],flush=True)
assert curves[0]==curves[1]
assert (out/'0/custom_tok.json').read_bytes()==(out/'1/custom_tok.json').read_bytes()
a,b=[torch.load(out/str(i)/'model.pt',map_location='cpu',weights_only=True) for i in range(2)]
assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
print('identical tokenizer, 16 logged losses, and',len(a),'final checkpoint tensors')
