"""Train-only comparison: isolate the first block or the other seven."""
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


def run(control, full, fixture, out, later_only=False):
    code = out/'code'
    shutil.copytree(control, code, ignore=shutil.ignore_patterns('__pycache__'))
    p = code/'model.py'
    base = p.read_text()
    other = (full/'model.py').read_text().split('class Block(nn.Module):',1)[1].split('class Net(nn.Module):',1)[0]
    forward = other[other.index('    def forward('):]
    old = "Block(d,h,c['inter']) for _ in range(c['layers'])"
    assert base.count(old) == 1
    mask = "j > 0" if later_only else "j == 0"
    p.write_text(base.replace('class Net(nn.Module):','class FFNFirstBlock(Block):\n'+forward+'class Net(nn.Module):').replace(old,f"(FFNFirstBlock if {mask} else Block)(d,h,c['inter']) for j in range(c['layers'])"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    torch.set_num_threads(1)
    for seed in (53,79):
        ck = out/str(seed)
        subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps','320','--seed',str(seed),'--data',str(fixture/'input'),'--out',str(ck)],env=env,check=True)
        ref = fixture/f'{seed}-0'
        for f in ('config.json','tokenizer.json'):
            assert (ck/f).read_bytes()==(ref/f).read_bytes()
        a,b = [json.loads((d/'train_stats.json').read_text()) for d in (ck,ref)]
        assert all(a[k]==b[k] for k in ('steps','input_tokens','seed','parameters','swa_steps'))
        r = score.worker(str(code),str(ck),str(fixture/'held.jsonl'),0,1,str(ck/'score.json'),device=torch.device('cpu'))
        s,t = [json.loads((fixture/f'{seed}-{i}'/'score.json').read_text()) for i in (0,1)]
        assert r['bytes_args']==s['bytes_args']==t['bytes_args']==58298 and r['causal']['ok'] and not r['offset_failures'] and not r['roundtrip_failures']
        baseline, partial, all_blocks = [v['bits_args']/v['bytes_args'] for v in (s,r,t)]
        print(json.dumps({'seed':seed,'baseline':baseline,('later' if later_only else 'first'):partial,'full':all_blocks,'recovered':(baseline-partial)/(baseline-all_blocks)}),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('control','full','fixture','out'):
        p.add_argument(k,type=Path)
    p.add_argument('--later-only',action='store_true')
    run(**vars(p.parse_args()))
