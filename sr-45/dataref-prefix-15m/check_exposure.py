"""Local diagnostic only: enumerate eligible half-stride crops, not sampler draws."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('source', type=Path)
p.add_argument('tokenizer', type=Path)
p.add_argument('sessions', type=Path)
a = p.parse_args()
sys.path.insert(0, str(a.source.resolve()))
import train as ref

tok = ref.M.CopyTikTok.load(str(a.tokenizer))
tagger = ref.ToolArgsTokenTagger(tok)
assert tagger.enabled
counts = {t: dict(crops=0, added=0, native_args=0, with_added=0) for t in (256, 8192, 16384, 32768)}
ndocs = 0
with gzip.open(a.sessions, 'rt') as f:
    for line in f:
        ids = tok.encode_to_numpy(json.loads(line)['text'])
        # Ignore unstructured examples rather than using the tagger's all-6 fallback.
        if not (ids == tagger.sh_id).any():
            continue
        ndocs += 1
        tags = tagger.tag_session_slice(ids, 0, len(ids))
        for t, c in counts.items():
            if len(ids) <= t:
                continue
            warm = t // 4
            for lo in sorted({min(i, len(ids)-t) for i in range(0, len(ids)-t+t//2, t//2)} - {0}):
                tt = tags[lo:lo+t]; xx = ids[lo:lo+t]
                valid = np.isin(tt, (6, 7)) & (xx != tok.eos_id)
                valid[1:] &= xx[:-1] != tok.eos_id
                added = int(valid[(warm+1)//2:warm].sum())
                c['added'] += added; c['native_args'] += int(valid[warm:].sum())
                c['crops'] += 1; c['with_added'] += int(added > 0)
print(json.dumps(dict(structured_sessions=ndocs, counts=counts)))
