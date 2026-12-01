"""Retrospective 32-byte copy coverage for calibration diagnostics. Never used in logits."""
import numpy as np


def copied_mask(raw, k=32):
    # Exact byte keys. The earliest occurrence suffices for the non-overlap test.
    first = {}; edges = np.zeros(len(raw)+1, np.int64)
    for i in range(len(raw)-k+1):
        j = first.setdefault(raw[i:i+k], i)
        if j+k <= i:
            edges[i] += 1; edges[i+k] -= 1
    return edges.cumsum()[:-1] > 0


def oracle_check():
    for raw in (b'', b'a'*64, b'abcdab', b'abcdefghijabcdefgabcde', 'π🐈π🐈'.encode()):
        for k in (1, 3, 6, 32):
            expected = np.zeros(len(raw), bool)
            for i in range(len(raw)-k+1):
                if raw[i:i+k] in raw[:i]: expected[i:i+k] = True
            assert np.array_equal(copied_mask(raw,k),expected)


def partition(text, offsets, spans, mask):
    raw=text.encode('utf-8'); copied=copied_mask(raw)
    b=np.r_[0, np.cumsum([len(c.encode('utf-8')) for c in text], dtype=np.int64)]
    assert b[-1] == len(raw)
    args=np.zeros(len(raw),bool)
    for a,z in spans: args[b[a]:b[z]]=True
    byte_counts=np.bincount(copied[args].astype(int),minlength=2)
    ix=np.flatnonzero(mask); lo=b[offsets[ix,0]]; hi=b[offsets[ix,1]]
    assert (hi>lo).all() and args[hi-1].all()
    flags=np.zeros(len(mask),bool); flags[ix]=copied[hi-1]
    n=np.r_[0,np.cumsum(copied)]; counts=n[hi]-n[lo]
    mixed=int(((counts>0)&(counts<hi-lo)).sum())
    return flags,byte_counts,mixed
