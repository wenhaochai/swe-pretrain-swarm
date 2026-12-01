"""Compare four vs eight heads against the existing broad D128 CPU controls."""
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
    trainer = code/'train.py'
    text = trainer.read_text()
    old = 'heads=8 if tiny else 8'
    assert text.count(old) == 1
    trainer.write_text(text.replace(old, 'heads=4 if tiny else 8'))
    sys.path.insert(0, str(code))
    from model import Net
    torch.set_num_threads(1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for seed in (19, 31):
        ref, ck = parent/f'{seed}-1', out/f'{seed}-1'
        cfg = json.loads((ref/'config.json').read_text())
        assert cfg['heads'] == 8 and cfg['dim'] == cfg['context'] == 128 and cfg['scale_residual_init']
        torch.manual_seed(seed); original = dict(Net(cfg).named_parameters())
        torch.manual_seed(seed); wide = dict(Net(dict(cfg,heads=4)).named_parameters())
        for n, w in original.items():
            if w.shape == wide[n].shape:
                assert torch.equal(w, wide[n])
            else:
                assert n.endswith(('.nq','.nk')) and w.numel() == 16 and wide[n].numel() == 32
        subprocess.run([sys.executable,'-IB',str(trainer),'--smoke','--steps','320','--seed',str(seed),'--data',str(fixture/'input'),'--out',str(ck)], env=env, check=True)
        assert (ck/'tokenizer.json').read_bytes() == (ref/'tokenizer.json').read_bytes()
        assert json.loads((ck/'config.json').read_text()) == dict(cfg,heads=4)
        s,t = [json.loads((r/'train_stats.json').read_text()) for r in (ck,ref)]
        assert all(s[k]==t[k] for k in ('steps','input_tokens','seed','swa_steps')) and s['parameters'] == t['parameters']+256
        r = score.worker(str(code),str(ck),str(fixture/'held.jsonl'),0,1,str(ck/'score.json'),device=torch.device('cpu'))
        base = json.loads((ref/'score.json').read_text())
        assert r['bytes_args']==base['bytes_args']==26233 and r['causal']['ok'] and not r['offset_failures'] and not r['roundtrip_failures']
        a,b = [v['bits_args']/v['bytes_args'] for v in (base,r)]
        print(json.dumps(dict(seed=seed, eight_heads=a, four_heads=b, delta=b-a, parameters=s['parameters'])),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('parent','fixture','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
