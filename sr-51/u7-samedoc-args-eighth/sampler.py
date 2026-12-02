"""Legal absolute starts, inclusive intervals. No corpus- or eval-dependent RNG."""
import hashlib
import numpy as np

WIDTH, LANE, DRAW = 128, 7, 510817


def legal(a, b, old, pos, width=WIDTH):
    """Union of starts covering a masked *target*, never offset zero.

    Opening and terminal windows are unique for their boundary flags. Interior
    replacements cannot acquire either flag. Remove old before counting ranks.
    """
    assert a <= old <= b-width
    if old in (a, b-width):
        return []
    spans = []
    for p in pos:
        l, h = max(a+1, int(p)-width+1), min(b-width-1, int(p)-1)
        if l > h:
            continue
        if spans and l <= spans[-1][1]+1:
            spans[-1] = (spans[-1][0], max(h, spans[-1][1]))
        else:
            spans.append((l,h))
    return [(x,y) for l,h in spans for x,y in ((l,min(h,old-1)), (max(l,old+1),h)) if x <= y]


def unrank(spans, k):
    for l,h in spans:
        if 0 <= k <= h-l:
            return l+k
        k -= h-l+1
    raise ValueError('rank outside union')


def plan(src, off, starts, positions, seed, eos, bos):
    rng = np.random.Generator(np.random.PCG64(DRAW+seed))
    logs, chosen = [], []
    digests = [hashlib.sha256(), hashlib.sha256()]
    for i, old in enumerate(starts):
        d = int(np.searchsorted(off[:,0], old, side='right')-1)
        assert d >= 0
        a,b = map(int, off[d]); assert a <= old <= b-WIDTH
        pos = positions(d, a, b)  # sorted absolute judge positions from this fit document
        selected = i%8 == LANE
        spans = legal(a,b,old,pos) if selected else []
        n = sum(h-l+1 for l,h in spans)
        new = unrank(spans, int(rng.integers(n))) if n else old
        counts = []; rows = []
        for s,digest in zip((old,new),digests):
            assert a <= s <= b-WIDTH
            row = np.asarray(src[s:s+WIDTH], dtype=np.int64)
            assert len(row)==WIDTH and eos not in row[:-1] and (row[-1]==eos)==(s+WIDTH==b)
            digest.update(row.tobytes()); rows.append(row)
            counts.append(int(pos.searchsorted(s+WIDTH)-pos.searchsorted(s+1)))
        assert (old==a)==(new==a) and (rows[0][0]==bos)==(rows[1][0]==bos)
        assert (old+WIDTH==b)==(new+WIDTH==b) and (not n or (counts[1]>0 and new!=old))
        logs.append(dict(step=i, fit_doc=d, old_start=old, new_start=new, selected=selected,
                         legal_distinct=n if selected else None, no_match=selected and not n,
                         changed_start=old!=new, changed_tokens=not np.array_equal(*rows),
                         opening=old==a, terminal=old+WIDTH==b, old_args=counts[0], new_args=counts[1]))
        chosen.append(new)
    return chosen, logs, [x.hexdigest() for x in digests]
