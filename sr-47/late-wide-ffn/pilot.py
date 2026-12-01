"""CPU screen: depth-dependent FFN width versus existing broad D128 fits."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
sys.path.append('/task')
from nanotb import score


def run(parent, fixture, out):
    code = out/'code'
    shutil.copytree(parent/'code', code, ignore=shutil.ignore_patterns('__pycache__'))
    model = code/'model.py'
    text = model.read_text()
    old = "Block(d,h,c['inter']) for _ in range(c['layers'])"
    new = "Block(d,h,c['inter']*(2 if i < c['layers']//2 else 4)//3) for i in range(c['layers'])"
    assert text.count(old) == 1
    model.write_text(text.replace(old, new))
    torch.set_num_threads(1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for seed in (19, 31):
        ref, ck = parent/f'{seed}-1', out/f'{seed}-1'
        subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps','320','--seed',str(seed),'--data',str(fixture/'input'),'--out',str(ck)],env=env,check=True)
        weights = torch.load(ck/'model.pt', map_location='cpu', weights_only=True)
        assert [weights[f'blocks.{j}.down.weight'].shape[1] for j in range(8)] == [256]*4 + [512]*4
        for f in ('config.json','tokenizer.json'):
            assert (ref/f).read_bytes() == (ck/f).read_bytes()
        a,b = [json.loads((p/'train_stats.json').read_text()) for p in (ref,ck)]
        assert all(a[k]==b[k] for k in ('steps','input_tokens','swa_steps','seed','parameters'))
        r = score.worker(str(code),str(ck),str(fixture/'held.jsonl'),0,1,str(ck/'score.json'),device=torch.device('cpu'))
        base = json.loads((ref/'score.json').read_text())
        assert r['bytes_args']==base['bytes_args']==26233 and r['causal']['ok'] and not r['offset_failures'] and not r['roundtrip_failures']
        control, treatment = [v['bits_args']/v['bytes_args'] for v in (base,r)]
        print(json.dumps(dict(seed=seed,control=control,late_wide=treatment,delta=treatment-control)),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('parent','fixture','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
