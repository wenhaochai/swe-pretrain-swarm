"""Yield true-target probabilities without feeding scoring queries into history."""
from collections import Counter


def scores(row, targets, eos, vocab):
    freq, den, hits = Counter(), Counter(), Counter()
    tail, n = (), 0
    for x, y in zip(row, targets, strict=True):
        x, y = int(x), int(y)
        if x == eos:
            freq.clear(); den.clear(); hits.clear()
            tail, n = (), 0
        else:
            for k in (1, 2, 4, 8):
                if k <= len(tail):
                    ctx = tail[-k:]
                    den[ctx] += 1; hits[ctx, x] += 1
            tail = (*tail, x)[-8:]
            freq[x] += 1; n += 1
        p = (freq[y] + 1/vocab)/(n+1)
        # A is a product of at most four rational shrinkage factors. Test the cap exactly.
        num = div = 1
        b = 0.
        for k in (1, 2, 4, 8):
            if k <= len(tail):
                ctx = tail[-k:]; d = den[ctx] + 4
                num *= 4; div *= d
                b = (hits[ctx, y] + 4*b)/d
        a = num/div; q = a*p+b
        active = 5*num < div
        capped = .2*p + .8*b/(1-a) if active else q
        yield p, q, capped, a, b, active
