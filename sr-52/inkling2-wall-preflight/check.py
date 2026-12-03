"""Run the unchanged staged trainer in wall mode; keep fixture and outputs outside Git."""
import gzip
import itertools
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile

import numpy as np


def main():
    work = Path(tempfile.mkdtemp(prefix='sr52-wall-mode-'))
    print(f'work={work}', flush=True)
    data = work / 'data'
    train = data / 'train'
    train.mkdir(parents=True)
    src = Path('/data/train')
    offsets = np.load(src / 'offsets.npy', mmap_mode='r')[:64]
    np.save(train / 'offsets.npy', offsets)
    (train / 'tokens.bin').symlink_to(src / 'tokens.bin')
    (data / 'tokenizer').symlink_to('/data/tokenizer')
    with gzip.open(src / 'sessions.jsonl.gz', 'rb') as inp, gzip.open(train / 'sessions.jsonl.gz', 'wb') as out:
        out.writelines(itertools.islice(inp, len(offsets)))
    out = work / 'out'
    out.mkdir()
    trainer = Path(__file__).resolve().parents[1] / 'inkling2-unloop24-sysmacro-60m/recipe/train.py'
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, NANOTB_MODE='speedrun', NANOTB_BUDGET_SECONDS='9000', GLOO_SOCKET_IFNAME='lo',
               CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               RAYON_NUM_THREADS='2', PYTHONDONTWRITEBYTECODE='1')
    env.pop('NANOTB_TRAIN_SECONDS', None)
    subprocess.run([sys.executable, '-I', '-m', 'torch.distributed.run', '--nnodes=1', '--nproc-per-node=2',
                    '--master-addr=127.0.0.1', f'--master-port={port}', str(trainer), '--data', str(data),
                    '--out', str(out), '--max_steps', '0', '--target_train_wall', '150', '--hidden', '64',
                    '--mlp_dim', '128', '--heads', '4', '--kv_heads', '2', '--head_dim', '16', '--d_rel', '8',
                    '--rel_extent', '32', '--sliding_window', '32', '--seq_len', '512', '--batch', '2',
                    '--target_vocab', '1024', '--tok_fit_docs', '32', '--tok_fit_slice_toks', '1024',
                    '--tok_fit_max_mb', '1', '--holdout_docs', '4', '--log_every', '1'], env=env, check=True)
    import torch
    sd = torch.load(out / 'model.pt', weights_only=True, map_location='cpu')
    assert sd and all(t.isfinite().all().item() for t in sd.values())
    s = json.loads((out / 'config.json').read_text())['train_summary']
    c = [json.loads(row) for row in (out / 'clock.jsonl').read_text().splitlines()]
    assert c[0]['world_size'] == 2 and not any(row.get('event') == 'end' for row in c)
    assert [(v['T'], v['B']) for v in s['stages']] == [(256,4),(512,2),(512,4)]
    assert sum(v['steps'] for v in s['stages']) == s['steps'] == c[-1]['step']
    assert all(v['steps'] > 0 for v in s['stages']) and abs(c[-1]['total'] - s['clock_s']) < .01
    print('PASS', {k:s[k] for k in ('steps','clock_s','wall_s','stages','swa')}, flush=True)


if __name__ == '__main__':
    main()
