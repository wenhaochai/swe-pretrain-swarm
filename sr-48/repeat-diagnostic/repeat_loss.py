"""Post-hoc on fixed argument targets of ONE held-training document/window.

Long: the whole target and a suffix of at least 32 bytes ending there match
bytes strictly before the target. Short: only the whole-token repeat test
passes. Unseen: no whole-token match (some constituent bytes may be common).
This is token loss attribution, not the fraction of bytes inside maximal copies.
Do not feed target-dependent labels back into prediction.
"""
import math


def repeat_loss(pieces, queries, base_nats, copy_nats):
    ends = [0]
    for piece in pieces:
        ends.append(ends[-1] + len(piece))
    text = b''.join(pieces)
    totals = {k: [0, 0, 0., 0.] for k in ('long', 'short', 'unseen')}
    for q, base, copy in zip(queries, base_nats, copy_nats, strict=True):
        t = int(q) + 1
        if not 1 <= t < len(pieces):
            raise IndexError(q)
        lo, hi = ends[t:t+2]
        size = hi - lo
        if not size or not all(math.isfinite(x) and x >= 0 for x in (base, copy)):
            raise ValueError('expected nonempty target bytes and finite NLLs')
        n = max(32, size)
        if hi >= n and text.find(text[hi-n:hi], 0, lo) != -1:
            key = 'long'
        elif text.find(pieces[t], 0, lo) != -1:
            key = 'short'
        else:
            key = 'unseen'
        row = totals[key]
        row[0] += 1
        row[1] += size
        row[2] += float(base)
        row[3] += float(copy)
    return totals
