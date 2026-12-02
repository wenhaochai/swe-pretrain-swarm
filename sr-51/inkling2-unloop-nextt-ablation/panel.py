"""Audit the fixed fit fixture and construct the held-TRAIN panel using metadata only."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path('/data/train')
FIT = 'f866c0aea13de0a685887c71492cbe1501aa45e76dff0b2e88adbd6cf9e57bf6'
OLD_PANEL = '51caf28b8d17e6a43bde76ca268b173efd68861d5627f90ef1846991d2fdf1b3'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit(fixture, panel, *, inspect=None):
    fp, pp = fixture / 'train/offsets.npy', panel / 'eval_ids.npy'
    assert digest(fp) == FIT and digest(pp) == OLD_PANEL
    off, alloff = np.load(fp), np.load(ROOT / 'offsets.npy')
    train = np.searchsorted(alloff[:, 0], off[:, 0])
    assert np.array_equal(alloff[train], off) and len(set(train)) == 1024
    legacy = np.load(pp).tolist()
    fit_ids = set(train)
    keys = []
    with gzip.open(ROOT / 'sessions.jsonl.gz', 'rt') as f:
        for i, line in enumerate(f):
            row = json.loads(line)
            keys.append(row['repo_key'])
            if inspect is not None:
                inspect(i, row, i in fit_ids)
    assert len(keys) == len(alloff) and all(keys)
    counts, fit = Counter(keys), {keys[i] for i in train}
    eligible = [i for i, key in enumerate(keys) if counts[key] == 1 and key not in fit]
    eligible_set = set(eligible)
    kept = [i for i in legacy if i in eligible_set]
    rest = [i for i in eligible if i not in kept]
    # Fixed order by repo-key hash, no length, target availability, or model outcomes.
    rest.sort(key=lambda i: hashlib.sha256(('sr51-U-panel-v1:' + keys[i]).encode()).digest())
    chosen = kept + rest[:48-len(kept)]
    repos = [keys[i] for i in chosen]
    assert len(set(repos)) == len(set(chosen)) == 48 and fit.isdisjoint(repos)
    assert all(counts[key] == 1 for key in repos)
    return dict(fixture_sha256=FIT, old_panel_sha256=OLD_PANEL, legacy_ids=legacy,
                retained_ids=kept, eval_ids=chosen, repo_keys=repos, fit_docs=len(train),
                fit_repos=len(fit), train_docs=len(keys), eligible_singletons=len(eligible))

if __name__ == '__main__':
    fixture, panel, out = map(Path, sys.argv[1:])
    with out.open('x') as f:
        json.dump(audit(fixture, panel), f, indent=2); f.write('\n')
