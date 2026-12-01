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


def disjoint_fixture(src, tr, held):
    from tokenizers import Tokenizer
    original = Tokenizer.from_file('/data/tokenizer/tokenizer.json')
    offsets = np.load(src / 'offsets.npy')
    raw = np.memmap(src / 'tokens.bin', dtype='uint32', mode='r')
    repos, fit, panel = set(), [], []
    end = 0
    with gzip.open(src / 'sessions.jsonl.gz', 'rt') as stream, (tr/'tokens.bin').open('xb') as dst:
        for i, line in enumerate(stream):
            row = json.loads(line)
            repo, text = row['repo_key'], row['text']
            if i < 17:
                repos.add(repo)
                continue
            if not repo or repo in repos:
                continue
            if len(fit) < 16:
                a, b = offsets[i]
                tokens = raw[a:b]
                assert original.decode(tokens.tolist(), skip_special_tokens=False).startswith(text)
                tokens.tofile(dst)
                fit.append((end, end + len(tokens)))
                end += len(tokens)
            else:
                if len(text) > 100000:
                    continue
                spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
                if not score.span_bytes(text, spans):
                    continue
                panel.append(json.dumps({'id': row['id'], 'text': text}))
            repos.add(repo)
            if len(panel) == 4:
                break
    assert len(fit) == 16 and len(panel) == 4
    np.save(tr / 'offsets.npy', np.array(fit, dtype=np.int64))
    held.write_text('\n'.join(panel) + '\n')


def main(root, replicate=False, updates=320):
    code = Path(__file__).resolve().parent
    src = Path('/data/train')
    data = root / 'input'
    tr = data / 'train'
    tr.mkdir(parents=True)
    (data / 'tokenizer').symlink_to('/data/tokenizer', target_is_directory=True)
    held = root / 'held.jsonl'
    if replicate:
        disjoint_fixture(src, tr, held)
    else:
        offsets = np.load(src / 'offsets.npy')[:16]
        np.save(tr / 'offsets.npy', offsets)
        np.memmap(src / 'tokens.bin', dtype='uint32', mode='r')[:offsets[-1, 1]].tofile(tr / 'tokens.bin')
        with gzip.open(src / 'sessions.jsonl.gz', 'rt') as f:
            fit_ids = {json.loads(next(f))['id'] for _ in offsets}
            row = json.loads(next(f))
            assert row['id'] not in fit_ids
            held.write_text(json.dumps({k: row[k] for k in ('id', 'text')}) + '\n')
    torch.set_num_threads(1)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    seeds = (19, 31) if replicate else (0, 1)
    for pair, seed in enumerate(seeds):
        codecs = set()
        for scaled in ((False, True) if pair == 0 else (True, False)):
            ck = root / f'{seed}-{int(scaled)}'
            args = [sys.executable, '-IB', str(code/'train.py'), '--smoke', '--steps', str(updates), '--seed', str(seed), '--data', str(data), '--out', str(ck)]
            subprocess.run(args + ([] if scaled else ['--control']), env=env, check=True)
            codecs.add(hashlib.sha256((ck/'tokenizer.json').read_bytes()).digest())
            stats = json.loads((ck/'train_stats.json').read_text())
            assert stats['steps'] == updates
            r = score.worker(str(code), str(ck), str(held), 0, 1, str(ck/'score.json'), device=torch.device('cpu'))
            assert r['causal']['ok'] and not r['roundtrip_failures'] and not r['offset_failures'] and r['bytes_args'] > 0
            print(json.dumps(dict(seed=seed, scaled=scaled, bpb=r['bits_args']/r['bytes_args'], bytes_args=r['bytes_args'], **{k:stats[k] for k in ('steps','input_tokens','swa_steps','clock_s','parameters')})), flush=True)
        assert len(codecs) == 1


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--replicate', action='store_true')
    p.add_argument('--updates', type=int, choices=(320, 640), default=320)
    args = p.parse_args()
    main(args.root.resolve(), args.replicate, args.updates)
