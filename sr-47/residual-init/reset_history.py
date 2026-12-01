"""Local training-only midpoint attention reset on exactly the full-context crops."""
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


def run(parent, fixture, cross, out):
    code = out/'code'
    shutil.copytree(parent/'code', code, ignore=shutil.ignore_patterns('__pycache__'))
    model = code/'model.py'
    text = model.read_text()
    old = 'h=self.hidden(rows[:,:T])[batch,picks]'
    assert text.count(old) == 1
    model.write_text(text.replace(old, 'assert T == 256\n        h=self.hidden(rows[:,:T].reshape(-1,128)).reshape(rows.size(0),T,-1)[batch,picks]'))
    torch.set_num_threads(1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for seed in (19, 31):
        name = f'{seed}-1'
        ck, ref = out/name, parent/name
        subprocess.run([sys.executable, '-IB', str(code/'train.py'), '--smoke', '--steps', '320', '--seed', str(seed), '--data', str(fixture/'input'), '--out', str(ck)], env=env, check=True)
        assert (ck/'tokenizer.json').read_bytes() == (ref/'tokenizer.json').read_bytes()
        s, t = [json.loads((r/'train_stats.json').read_text()) for r in (ck,ref)]
        assert all(s[k]==t[k] for k in ('seed','steps','input_tokens','parameters','swa_steps'))
        dst = ck/'eval128'; dst.mkdir()
        config = json.loads((ck/'config.json').read_text()); assert config['context'] == 256
        (dst/'config.json').write_text(json.dumps(dict(config, context=128)))
        for f in ('tokenizer.json','model.pt'):
            (dst/f).symlink_to((ck/f).resolve())
        r = score.worker(str(code),str(dst),str(fixture/'held.jsonl'),0,1,str(dst/'score.json'),device=torch.device('cpu'))
        base = json.loads((cross/f'256-{name}'/'score.json').read_text())
        assert r['bytes_args']==base['bytes_args']==26233 and r['causal']['ok'] and not r['offset_failures'] and not r['roundtrip_failures']
        full,reset = [a['bits_args']/a['bytes_args'] for a in (base,r)]
        print(json.dumps(dict(seed=seed, full=full, reset=reset, delta=reset-full)),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('parent','fixture','cross','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
