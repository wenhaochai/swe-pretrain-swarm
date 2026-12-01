"""Local ablation of smoke retokenization breadth; the production trainer is unchanged."""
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


def run(fixture, out):
    src = Path(__file__).resolve().parent
    code = out / 'code'
    code.mkdir()
    for name in ('model.py', 'codec.py', 'data.py'):
        shutil.copyfile(src/name, code/name)
    train = (src/'train.py').read_text()
    old = '32768 if tiny else 8_388_608'
    assert train.count(old) == 1
    (code/'train.py').write_text(train.replace(old, 'len(src) if tiny else 8_388_608'))
    offsets = np.load(fixture/'input/train/offsets.npy')
    widths = offsets[:, 1] - offsets[:, 0]
    assert len(widths) == 16 and min(widths) >= 131
    print('source-token breadth:', int(np.minimum(widths, 65536).sum()), flush=True)
    torch.set_num_threads(1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for seed in (19, 31):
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
            assert all(stats[k] == base[k] for k in ('seed', 'steps', 'input_tokens', 'parameters', 'swa_steps'))
            r = score.worker(str(code), str(ck), str(fixture/'held.jsonl'), 0, 1, str(ck/'score.json'), device=torch.device('cpu'))
            assert r['causal']['ok'] and not r['roundtrip_failures'] and not r['offset_failures'] and r['bytes_args'] == 26233
            print(json.dumps(dict(seed=seed, scaled=scaled, docs=docs, bpb=r['bits_args']/r['bytes_args'])), flush=True)


if __name__ == '__main__':
    run(*map(lambda s: Path(s).resolve(), sys.argv[1:]))
