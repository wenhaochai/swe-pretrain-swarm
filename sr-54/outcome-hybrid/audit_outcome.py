"""Train-only outcome confounding diagnostic, not a component of the timed recipe.

python -I audit_outcome.py /data/train/sessions.jsonl.gz 4096
Group out-of-fold by instance; compare baseline, source metadata, and length proxy.
"""
import gzip
import hashlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict


def audit(path, limit):
    folds = [[] for _ in range(5)]
    with gzip.open(path, 'rt') as f:
        for line in itertools.islice(f, limit):
            r = json.loads(line); y = r.get('resolved')
            if y not in (0, 1): continue
            key = str((r.get('dataset'), r.get('instance_id') or r['id'])).encode()
            fold = int.from_bytes(hashlib.sha256(key).digest()[:4], 'little') % len(folds)
            text = r['text']; source = (r.get('dataset'), r.get('model'), r.get('language'))
            folds[fold].append((source, len(text.encode()).bit_length(), y))
    sums = Counter(); support = Counter()
    for i, test in enumerate(folds):
        train = [r for j, f in enumerate(folds) if j != i for r in f]
        p = (sum(r[2] for r in train)+.5)/(len(train)+1)
        keys = {'source':lambda s,l:s, 'length':lambda s,l:l, 'joint':lambda s,l:(s,l)}
        for name, group in keys.items():
            stats = defaultdict(Counter)
            for s,l,y in train: stats[group(s,l)][y] += 1
            for s,l,y in test:
                cnt = stats[group(s,l)]; n = sum(cnt.values()); q = (cnt[1]+16*p)/(n+16)
                sums[name] -= math.log2(q if y else 1-q); support[name] += int(n>0)
        sums['global'] -= sum(math.log2(p if y else 1-p) for _,_,y in test)
    n = sum(map(len,folds)); print('sessions',n,'resolved',sum(y for f in folds for _,_,y in f),'fold_sizes',list(map(len,folds)))
    for name in ['global','source','length','joint']:
        print(name,'heldout_bits_per_label',round(sums[name]/n,6),'groups_seen_frac',round(support[name]/n,4) if name!='global' else 1.)


if __name__ == '__main__':
    audit(sys.argv[1], int(sys.argv[2]))
