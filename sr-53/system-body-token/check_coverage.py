"""Check train-wide coverage of the short pilot dictionary; print aggregates only."""
import sys
from collections import Counter
import numpy as np
sys.path.insert(0, sys.argv[1])
import train as tr

src, offs = tr.load_source_tokens('/data/train')
dec = tr.SourceDecoder('/data/tokenizer/tokenizer.json')
tok = tr.M.CopyTikTok.load(sys.argv[2])
# Exclude the entire contiguous prefix used in preceding CPU screens.
indices = np.random.default_rng(5301).choice(np.arange(576, len(offs)), size=1024, replace=False)
counts = Counter()
by_quartile = np.zeros((4, 2), dtype=int)
for idx in indices:
    lo, hi = map(int, offs[idx])
    ends = np.flatnonzero(src[lo:min(hi, lo + 16384)] == dec.eot_id)
    q = 4 * int(idx) // len(offs)
    by_quartile[q, 1] += 1
    if not len(ends):
        counts['no_eot'] += 1
        continue
    text, _, _ = dec.decode_body(src, lo, lo + int(ends[0]) + 1)
    prefix, suffix = tok._split_system(text)
    if prefix:
        assert tok.decode(prefix) + suffix == text
        counts['hit'] += 1
        by_quartile[q, 0] += 1
    else:
        counts['unrecognized'] += 1
print('training sessions only; counts:', dict(counts), 'hits/total by session-index quartile:', by_quartile.tolist())
