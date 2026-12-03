"""Instrument the pinned crop replay without changing its sampling or selection."""
import hashlib, json, sys, tempfile
from collections import Counter
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parent.parent / 'data-v2-extra-crop-choice'
source = (base / 'crops.py').read_bytes()
assert hashlib.sha256(source).hexdigest() == '8445857bf4dafd711b9305de3939b0e39740ddbb3f34070a2573770f1f8853e8'
reference = json.loads((base / 'checked.json').read_text())
by_stratum = {}

def split(win, role, off, lut, eos):
    pair_ids = lut[win].astype(np.int64)
    keys = (pair_ids[:-1] << 16) | pair_ids[1:]
    _, first, group = np.unique(keys, return_index=True, return_inverse=True)
    visible = first[group] < np.arange(len(keys))
    valid = (win[:-1] != eos) & (win[1:] != eos)
    if off: valid[:2047] = False  # target index 2048 is eligible
    copies = (role[1:] == 7) & valid
    assert not np.any((role[1:] == 6) & valid & visible)
    return np.array([np.count_nonzero(copies & visible), np.count_nonzero(copies & ~visible)])

def observe(ids, full, a, b, ca, cb, delta, rank, k, tag, tok, T):
    def one(off): return split(ids[off:off+T],full[off:off+T],off,tag.canon_lut,tok.eos_id)
    na, al = one(a), one(b)
    assert sum(na) == ca[7] and sum(al) == cb[7]
    h = by_stratum.setdefault(f'{rank}:{k}',Counter())
    for label, counts in [('native',na),('chosen',al if delta>0 else na)]:
        for metric, n in zip(('visible','outside_only'),counts): h[label+'_'+metric] += int(n)

hook = '                h[\'switched\']+='
s = source.decode(); assert s.count(hook)==1
s = s.replace(hook,'                observe(ids,full,a,b,ca,cb,delta,rank,k,tag,tok,T)\n'+hook)
dest = Path(sys.argv[3]); assert not dest.exists()
with tempfile.TemporaryDirectory() as d:
    sys.argv[3] = str(Path(d)/'replay.json'); exec(compile(s,'crops.py','exec'),{'observe':observe})
    replay = json.loads(Path(sys.argv[3]).read_text()); assert replay['results']==reference['results'] and replay['total']==reference['total']
total = sum(by_stratum.values(), Counter()); print(total,flush=True)
with dest.open('x') as f: json.dump(dict(strata=by_stratum,total=total),f,indent=2); f.write('\n')
