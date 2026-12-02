"""Two unmodified trainers, each fit+train from scratch; no dev data."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import torch

HERE = Path(__file__).resolve().parent
RECIPE=HERE.parent/'system-role-worker/recipe'
BASE='985e99e5'
ARGS = '''--data /data --seed 1 --max_steps 8 --batch 2 --seq_len 256 --hidden 64 --heads 4 --kv_heads 4 --layers 2 --mlp_dim 128 --target_vocab 4096 --tok_fit_docs 96 --tok_fit_slice_toks 1024 --tok_fit_max_mb 4 --tok_fit_tc_frac 0.10 --prog_3stage 0 --compile 0 --ctx_warmup 64 --window_schedule 128,-1 --ptr_enable 0 --ema_enable 0 --dyn_eval 0 --log_every 1'''.split()


def compare(tmp):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
    env = dict(os.environ, NANOTB_ROOT='/task', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', CUDA_VISIBLE_DEVICES='')
    ref=tmp/'original'; ref.mkdir()
    for name in subprocess.check_output(['git','-C',str(HERE),'ls-tree','--full-tree','--name-only',BASE+':sr-54/system-role-worker/recipe'],text=True).splitlines():
        (ref/name).write_bytes(subprocess.check_output(['git','-C',str(HERE),'show',BASE+':sr-54/system-role-worker/recipe/'+name]))
    RECIPES=[(ref,'1c277ddf505a9fda35c8a8dab1251b4740393ecff35a525e6e20e5964208c33b'),(RECIPE,'6188c92379afc3f73c76e30b22679fbddd7e4a6f9e2aa9a7c7af6a954138ebc8')]
    records = []
    for j,(recipe, sha) in enumerate(RECIPES):
        assert hashlib.sha256((recipe/'train.py').read_bytes()).hexdigest() == sha
        out = tmp/str(j)
        result = subprocess.run([sys.executable,'-IB',str(recipe/'train.py'),*ARGS,'--out',str(out)],
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,text=True,env=env)
        if result.returncode: raise RuntimeError(result.stdout[-4000:])
        log = result.stdout
        rows = re.findall(r'^step=\s*(\d+).*? loss=([0-9.]+) args_nll=([0-9.]+)',log,re.M)
        assert [int(x[0]) for x in rows] == list(range(1,9))
        docs = int(re.search(r'^\[setup\].*?\((\d+)/\d+ docs,',log,re.M)[1]); assert docs==160
        tok = (out/'custom_tok.json').read_bytes(); assert json.loads(tok)['vocab_size'] == 4096 and json.loads(tok)['system_bodies']
        records.append((tok,rows,docs,torch.load(out/'model.pt',map_location='cpu',weights_only=True)))
        print('completed arm',j,'last loss / args NLL',rows[-1][1:],flush=True)
    a,b = records
    assert a[:3] == b[:3]
    assert a[3].keys() == b[3].keys()
    for key, tensor in a[3].items():
        other=b[3][key]
        assert tensor.shape == other.shape and tensor.dtype == other.dtype
        assert torch.equal(tensor.contiguous().reshape(-1).view(torch.uint8),other.contiguous().reshape(-1).view(torch.uint8)),key
    print(json.dumps(dict(seed=1,vocab=4096,system_body_symbols=len(json.loads(a[0])['system_bodies']),docs=a[2],logged_step_loss_args_nll=a[1],
          checkpoint_tensor_count=len(a[3]),tokenizer_sha256=hashlib.sha256(a[0]).hexdigest())),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as p: compare(Path(p))
