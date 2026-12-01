"""Local factorial diagnostic; do not pack fixtures, temporary code or checkpoints."""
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


def run(fixture, out, seed):
    code = Path(__file__).resolve().parent
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    torch.set_num_threads(1)
    ref = fixture / f'{seed}-0'
    stats = json.loads((ref/'train_stats.json').read_text())
    result = {}
    for arm, remove in [('none', None), ('both', None), ('attention', 'down'), ('ffn', 'o')]:
        if remove is None:
            ck = fixture / f'{seed}-{int(arm == "both")}'
            r = json.loads((ck/'score.json').read_text())
        else:
            branch = out / arm / 'src'
            branch.mkdir(parents=True)
            for name in ('codec.py', 'data.py', 'train.py'):
                shutil.copyfile(code/name, branch/name)
            model = (code/'model.py').read_text()
            line = f'                    block.{remove}.weight.mul_(scale)\n'
            assert model.count(line) == 1
            (branch/'model.py').write_text(model.replace(line, ''))
            ck = out / arm / 'ck'
            subprocess.run([sys.executable, '-IB', str(branch/'train.py'), '--smoke', '--steps', '320', '--seed', str(seed), '--data', str(fixture/'input'), '--out', str(ck)], env=env, check=True)
            # Scoring loads trained tensors; all arms have identical forward computation.
            r = score.worker(str(code), str(ck), str(fixture/'held.jsonl'), 0, 1, str(ck/'score.json'), device=torch.device('cpu'))
        assert (ck/'tokenizer.json').read_bytes() == (ref/'tokenizer.json').read_bytes()
        s = json.loads((ck/'train_stats.json').read_text())
        assert all(s[k] == stats[k] for k in ('seed', 'steps', 'swa_steps', 'input_tokens', 'parameters'))
        assert r['causal']['ok'] and not r['roundtrip_failures'] and not r['offset_failures'] and r['bytes_args'] == 26233
        result[arm] = r['bits_args']/r['bytes_args']
        print(arm, result[arm], flush=True)
    print('interaction', result['both'] - result['attention'] - result['ffn'] + result['none'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('fixture', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--seed', type=int, default=19)
    a = p.parse_args()
    run(a.fixture.resolve(), a.out.resolve(), a.seed)
