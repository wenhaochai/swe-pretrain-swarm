"""Local paired CPU screen; outputs must not be packaged for submission."""
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append('/task')
from nanotb import score


def main(root):
    code = Path(__file__).resolve().parent
    src = Path('/data/train')
    data = root / 'input'
    tr = data / 'train'
    tr.mkdir(parents=True)
    (data / 'tokenizer').symlink_to('/data/tokenizer', target_is_directory=True)
    offsets = np.load(src / 'offsets.npy')[:16]
    np.save(tr / 'offsets.npy', offsets)
    np.memmap(src / 'tokens.bin', dtype='uint32', mode='r')[:offsets[-1, 1]].tofile(tr / 'tokens.bin')
    held = root / 'held.jsonl'
    with gzip.open(src / 'sessions.jsonl.gz', 'rt') as f:
        fit_ids = {json.loads(next(f))['id'] for _ in offsets}
        row = json.loads(next(f))
        assert row['id'] not in fit_ids
        held.write_text(json.dumps({k: row[k] for k in ('id', 'text')}) + '\n')
    torch.set_num_threads(1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    for seed in (0, 1):
        codecs = set()
        for scaled in ((False, True) if seed == 0 else (True, False)):
            ck = root / f'{seed}-{int(scaled)}'
            args = [sys.executable, '-IB', str(code/'train.py'), '--smoke', '--steps', '320', '--seed', str(seed), '--data', str(data), '--out', str(ck)]
            subprocess.run(args + ([] if scaled else ['--control']), env=env, check=True)
            codecs.add(hashlib.sha256((ck/'tokenizer.json').read_bytes()).digest())
            stats = json.loads((ck/'train_stats.json').read_text())
            assert stats['steps'] == 320
            r = score.worker(str(code), str(ck), str(held), 0, 1, str(ck/'score.json'), device=torch.device('cpu'))
            assert r['causal']['ok'] and not r['roundtrip_failures'] and not r['offset_failures'] and r['bytes_args'] > 0
            print(json.dumps(dict(seed=seed, scaled=scaled, bpb=r['bits_args']/r['bytes_args'], bytes_args=r['bytes_args'], **{k:stats[k] for k in ('steps','input_tokens','swa_steps','clock_s','parameters')})), flush=True)
        assert len(codecs) == 1


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
