"""Paired initial static holdout split, train source lengths and synthetic metadata."""
import ast
import collections
import json
from pathlib import Path
import subprocess
import time

import numpy as np

HERE = Path(__file__).resolve().parent
TRAIN = 'sr-53/macro-static-trunk/recipe/train.py'
PICK = 'pick_unseen_holdout_docs'
SPLIT = 'split_and_guard_holdout_docs'


def load(text):
    tree = ast.parse(text)
    tree.body = [n for n in tree.body if getattr(n, 'name', '') in (PICK, SPLIT)]
    ns = dict(np=np, collections=collections)
    exec(compile(tree, TRAIN, 'exec'), ns)
    return ns


def main():
    orig = subprocess.check_output(['git', '-C', str(HERE), 'show', 'b16c18d1:'+TRAIN], text=True)
    arms = [load(orig), load((HERE.parents[1]/TRAIN).read_text())]
    offs = np.load('/data/train/offsets.npy', mmap_mode='r', allow_pickle=False)
    n = len(offs); lengths = np.diff(offs, axis=1).ravel()
    low = max(512, min(16384, int(np.quantile(lengths, .15))))
    high = max(32768, int(np.quantile(lengths, .9)))
    eligible = np.flatnonzero((lengths >= low) & (lengths <= high))
    assert len(eligible) >= 32
    for regime in ('repo-sufficient', 'prompt-fallback', 'both-fallbacks', 'missing-meta'):
        repos = ['shared'] * n
        nr = 32 if regime == 'repo-sufficient' else 5
        for i in eligible[:nr]: repos[i] = str(i)
        ph = np.arange(n, dtype=np.uint64)
        if regime == 'both-fallbacks':
            ph[:] = n
            # Includes prior repo candidates, and new prompt-only candidates.
            ph[eligible[2:10]] = np.arange(8)
        meta = None if regime == 'missing-meta' else (None, repos, None)
        rows = []
        for seed in range(6):
            picked = [ns[PICK](offs, meta, ph, 16, seed, 32768) for ns in arms]
            assert picked[0] == picked[1] and len(set(picked[0])) == 16
            pair = [None, None]; results = [None, None]
            for j in (seed % 2, 1-seed % 2):
                wall, cpu = time.perf_counter_ns(), time.process_time_ns()
                results[j] = arms[j][SPLIT](offs, meta, ph, 0, 16, seed, 32768)
                pair[j] = [(time.perf_counter_ns()-wall)/1e6, (time.process_time_ns()-cpu)/1e6]
            assert results[0] == results[1] and results[0][1] == picked[0]
            rows.append(pair)
        print(json.dumps(dict(regime=regime, docs=n, split_ms=rows)), flush=True)


if __name__ == '__main__': main()
