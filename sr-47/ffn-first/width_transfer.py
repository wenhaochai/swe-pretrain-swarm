"""Width transfer of the parallel first block on the 19/31 diagnostic panel."""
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


def run(control, parallel, fixture, out, second_panel=False):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    torch.set_num_threads(1)
    for name in ('codec.py','train.py','data.py'):
        assert (control/name).read_bytes()==(parallel/name).read_bytes()
    arms = [('control',control),('parallel',parallel)]
    for label,source in arms:
        d = out/label
        shutil.copytree(source,d,ignore=shutil.ignore_patterns('__pycache__'))
        p = d/'train.py'
        text = p.read_text()
        for a,b in [('dim=128 if tiny','dim=256 if tiny'),('inter=384 if tiny','inter=768 if tiny')]:
            assert text.count(a)==1
            text=text.replace(a,b)
        p.write_text(text)
    seeds, sessions, nbytes = ((53,79),8,58298) if second_panel else ((19,31),4,26233)
    for seed in seeds:
        checks, scores = [], {}
        for label,_ in (arms if seed==seeds[0] else reversed(arms)):
            code,ck = out/label,out/f'{seed}-{label}'
            subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps','320','--seed',str(seed),'--data',str(fixture/'input'),'--out',str(ck)],env=env,check=True)
            cfg=json.loads((ck/'config.json').read_text()); stats=json.loads((ck/'train_stats.json').read_text())
            assert (cfg['dim'],cfg['inter'],cfg['heads'],cfg['context'])==(256,768,8,128)
            assert stats['steps']==320 and stats['input_tokens']==81920
            checks.append((cfg,(ck/'tokenizer.json').read_bytes(),stats['parameters'],stats['swa_steps']))
            r=score.worker(str(code),str(ck),str(fixture/'held.jsonl'),0,1,str(ck/'score.json'),device=torch.device('cpu'))
            assert r['sessions']==sessions and r['bytes_args']==nbytes and r['causal']['ok'] and not r['offset_failures'] and not r['roundtrip_failures']
            scores[label]=r['bits_args']/r['bytes_args']
            print(json.dumps(dict(seed=seed,arm=label,bpb=scores[label],trainer_s=stats['trainer_elapsed_s'])),flush=True)
        assert checks[0]==checks[1]
        print('paired delta',seed,scores['parallel']-scores['control'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('control','parallel','fixture','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--second-panel',action='store_true')
    run(**vars(p.parse_args()))
