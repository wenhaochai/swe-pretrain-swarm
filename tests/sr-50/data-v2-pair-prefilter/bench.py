"""Reuse the pinned control/panel/timing loop; replace only the candidate pair search."""
import hashlib
from pathlib import Path
import numpy as np


def bucket(x):
    return ((x >> 16) * 40503 ^ x) & 65535


def matches(keys, pairs):
    present = np.zeros(65536, dtype=bool)
    present[bucket(keys)] = True
    pos = np.flatnonzero(present[bucket(pairs)])
    probe = pairs[pos]
    idx = np.searchsorted(keys, probe)
    keep = (idx < len(keys)) & (keys[np.minimum(idx, len(keys)-1)] == probe)
    return pos[keep], idx[keep]


# All 64 distinct pairs land in bucket zero, including pairs above the largest key.
hi = np.arange(64, dtype=np.int64)
pairs = ((hi << 16) | ((hi * 40503) & 65535))[::-1].repeat(3)
keys = np.unique(pairs)[1::4]
assert len(np.unique(bucket(pairs))) == 1
p, i = matches(keys, pairs)
assert np.array_equal(p, np.flatnonzero(np.isin(pairs, keys))) and np.array_equal(keys[i], pairs[p])

harness = (Path(__file__).resolve().parent.parent/'data-v2-pair-groups'/'groups.py').read_bytes()
assert hashlib.sha256(harness).hexdigest() == '92389e2fa0201245471ee955e43d3c32edef33a8d41f564919e72e8b819ce750'
s = harness.decode()
s = s[:s.index('def grouped')] + s[s.index('tok=tr.M.CopyTikTok'):]
a = s.index(';lo=src.index'); b = s.index('info=es.auto_discover_subsets', a)
s = s[:a] + '''
lo=src.index('        idx_c = np.searchsorted');hi=src.index('        first_q =',lo)
src=src[:lo]+'        q_c, u_c = matches(uniq_keys, bg_canon)\\n'+src[hi:]
ns={};exec(compile(src,'<prefilter>','exec'),dict(tr.__dict__,matches=matches),ns);candidate.tag_session_slice=types.MethodType(ns['tag_session_slice'],candidate)
''' + s[b:]
s = s.replace("else 'grouped'", "else 'prefilter'").replace('fixtures=110','distinct_colliding_pairs=64')
exec(compile(s, '<fixed-panel>', 'exec'))
