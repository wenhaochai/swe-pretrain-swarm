"""Local ablation of smoke retokenization breadth; the production trainer is unchanged."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

sys.path.append('/task')
from nanotb import score


def run(fixture, out, width=64, context=128):
    src = Path(__file__).resolve().parent
    code = out / 'code'
    code.mkdir()
    for name in ('model.py', 'codec.py', 'data.py'):
        shutil.copyfile(src/name, code/name)
    train = (src/'train.py').read_text()
    old = '32768 if tiny else 8_388_608'
    assert train.count(old) == 1
    train = train.replace(old, 'len(src) if tiny else 8_388_608')
    for key, original, value in [('dim', 64, width), ('heads', 4, width//16), ('inter', 192, 3*width)]:
        old = f'{key}={original} if tiny'
        assert train.count(old) == 1
        train = train.replace(old, f'{key}={value} if tiny')
    for old, new in [('context=128 if tiny', f'context={context} if tiny'),
                     ('T,B=(128,2) if tiny', f'T,B=({context},{256//context}) if tiny')]:
        assert train.count(old) == 1
        train = train.replace(old, new)
    (code/'train.py').write_text(train)
    offsets = np.load(fixture/'input/train/offsets.npy')
    widths = offsets[:, 1] - offsets[:, 0]
    assert len(widths) == 16 and min(widths) >= context + 3
    print('source-token breadth:', int(np.minimum(widths, 65536).sum()), flush=True)
    torch.set_num_threads(1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for seed in (19, 31):
        counts = set()
        for scaled in ((False, True) if seed == 19 else (True, False)):
            ck = out / f'{seed}-{int(scaled)}'
            ref = fixture / ck.name
            cmd = [sys.executable, '-IB', str(code/'train.py'), '--smoke', '--steps', '320', '--seed', str(seed), '--data', str(fixture/'input'), '--out', str(ck)]
            log = subprocess.check_output(cmd + ([] if scaled else ['--control']), env=env, text=True)
            print(log, flush=True)
            docs = int(re.search(r'rank0_docs=(\d+)', log)[1])
            assert docs == 16 and (ck/'tokenizer.json').read_bytes() == (ref/'tokenizer.json').read_bytes()
            stats = json.loads((ck/'train_stats.json').read_text())
            base = json.loads((ref/'train_stats.json').read_text())
            assert all(stats[k] == base[k] for k in ('seed', 'steps', 'input_tokens', 'swa_steps'))
            counts.add(stats['parameters'])
            if width == 64:
                assert stats['parameters'] == base['parameters']
            r = score.worker(str(code), str(ck), str(fixture/'held.jsonl'), 0, 1, str(ck/'score.json'), device=torch.device('cpu'))
            assert r['causal']['ok'] and not r['roundtrip_failures'] and not r['offset_failures'] and r['bytes_args'] == 26233
            print(json.dumps(dict(seed=seed, scaled=scaled, docs=docs, width=width, context=context, parameters=stats['parameters'], bpb=r['bits_args']/r['bytes_args'])), flush=True)

        assert len(counts) == 1


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('fixture', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--width', type=int, choices=(64, 128), default=64)
    p.add_argument('--context', type=int, choices=(128, 256), default=128)
    a = p.parse_args()
    run(a.fixture.resolve(), a.out.resolve(), a.width, a.context)
