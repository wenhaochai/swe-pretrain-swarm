"""Paired cap80 next-token queries. State contains only ingested inputs."""
from collections import Counter


def fold(p, levels):
    num = den = 1
    b = 0.
    for total, hit in levels:
        num *= 4
        den *= total+4
        b = (hit+4*b)/(total+4)
    a = num/den
    if 5*num < den:
        return .2*p + .8*b/(1-a), .2, b == 0
    return a*p+b, a, b == 0


def scores(inputs, targets, eos, vocab):
    freq, nexts = Counter(), {}
    tail, n = (), 0
    for x, y in zip(inputs, targets, strict=True):
        x, y = int(x), int(y)
        if x == eos:
            freq.clear(); nexts.clear(); tail, n = (), 0
        else:
            for k in (1,2,4,8):
                if k > len(tail): break
                key = tail[-k:]
                if key not in nexts: nexts[key] = [0, Counter()]
                entry = nexts[key]; entry[0] += 1; entry[1][x] += 1
            tail = (*tail, x)[-8:]; freq[x] += 1; n += 1
        p = (freq[y]+1/vocab)/(n+1)
        levels = []
        for k in (1,2,4,8):
            if k > len(tail): break
            entry = nexts.get(tail[-k:])
            levels.append((entry[0],entry[1][y]) if entry else (0,0))
        longer = levels[1:]
        yield (*fold(p,levels), *fold(p,longer), any(d for d,_ in longer))
