"""CPU screen: FFN-first residual order versus existing broad D128 fits."""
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


def run(parent, fixture, out, unscaled=False):
    code = out/'code'
    shutil.copytree(parent/'code', code, ignore=shutil.ignore_patterns('__pycache__'))
    model = code/'model.py'
    text = model.read_text()
    start = text.index('        q,k,v = self.qkv(')
    split = text.index('        g,u = self.gate_up(', start)
    end = text.index('\n\n', split)
    attention, ffn = text[start:split], text[split:end]
    assert attention.count('x = x + self.o(') == ffn.count('return x + ') == 1
    model.write_text(text[:start] + ffn.replace('return x + ', 'x = x + ') + '\n' +
                     attention.replace('x = x + self.o(', 'return x + self.o(').rstrip() + text[end:])
    torch.set_num_threads(1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for seed in (19, 31):
        arm = f'{seed}-{int(not unscaled)}'
        ref, ck = parent/arm, out/arm
        subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps','320','--seed',str(seed),'--data',str(fixture/'input'),'--out',str(ck)]+(['--control'] if unscaled else []),env=env,check=True)
        for f in ('config.json','tokenizer.json'):
            assert (ref/f).read_bytes() == (ck/f).read_bytes()
        a,b = [json.loads((p/'train_stats.json').read_text()) for p in (ref,ck)]
        assert all(a[k]==b[k] for k in ('steps','input_tokens','swa_steps','seed','parameters'))
        r = score.worker(str(code),str(ck),str(fixture/'held.jsonl'),0,1,str(ck/'score.json'),device=torch.device('cpu'))
        base = json.loads((ref/'score.json').read_text())
        assert r['bytes_args']==base['bytes_args']==26233 and r['causal']['ok'] and not r['offset_failures'] and not r['roundtrip_failures']
        control, treatment = [v['bits_args']/v['bytes_args'] for v in (base,r)]
        print(json.dumps(dict(seed=seed,scaled=not unscaled,control=control,ffn_first=treatment,delta=treatment-control)),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('parent','fixture','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--unscaled',action='store_true')
    run(**vars(p.parse_args()))
