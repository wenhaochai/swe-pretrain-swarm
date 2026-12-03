"""Causal window-local sparse continuation histograms; all sums use their full support."""
from collections import Counter


def gate(p, additive, p_max):
    g = 1 - p_max
    return (1-g)*p + g*additive

def scores(row, targets, eos, vocab):
    freq, tables, tail, n, peak = Counter(), {}, (), 0, 0
    for x, y in zip(row, targets, strict=True):
        x, y = int(x), int(y)
        if x == eos:
            freq.clear(); tables.clear(); tail, n, peak = (), 0, 0
        else:
            for k in (1, 2, 4, 8):
                if k <= len(tail):
                    ctx = tail[-k:]
                    if ctx not in tables: tables[ctx] = [0, Counter()]
                    tab = tables[ctx]; tab[0] += 1; tab[1][x] += 1
            tail = (*tail, x)[-8:]; n += 1; freq[x] += 1
            peak = max(peak, freq[x])
        p = (freq[y]+1/vocab)/(n+1)
        num = div = 1
        b = mean_b = 0.
        for k in (1, 2, 4, 8):
            if k > len(tail): break
            tab = tables.get(tail[-k:])
            if tab is None: continue
            d, counts = tab
            # sum_t p(t) h(t); integer dot product plus exact smoothing mass.
            mean_hits = (sum(freq[t]*h for t,h in counts.items())+d/vocab)/(n+1)
            mean_b = (mean_hits+4*mean_b)/(d+4)
            b = (counts[y]+4*b)/(d+4); num *= 4; div *= d+4
        a = num/div
        if 5*num < div:
            scale = .8/(1-a); a = .2; b *= scale; mean_b *= scale
        r = b/a; z = 1+mean_b/a
        p_max = (peak+1/vocab)/(n+1)
        add = a*p+b
        yield p, add, p*(1+r)/z, gate(p, add, p_max), 1-a, (1-p_max)*(1-a), p_max
