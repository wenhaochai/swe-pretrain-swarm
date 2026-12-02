"""Write one packed bin into caller-owned contiguous rows; no persistent state."""


def assemble_into(toks, cats_mmap, segs, ids, cats, elig, bos_id, eos_id, orphan_damp=True, orphan_prefix=0):
    pos = 0
    for sid, lo, hi, sf in segs:
        n = hi - lo
        end = pos + n
        ids[pos:end] = toks[lo:hi]
        start = pos + min(sf, n)
        cats[pos:start] = 0
        elig[pos:start] = False
        if sf < n:
            elig[start:end] = True
            if sid >= 0:
                cats[start:end] = cats_mmap[lo+sf:hi]
                if orphan_damp and sf > 0 and orphan_prefix > sf:
                    sub = cats[start:min(end, start + orphan_prefix - sf)]
                    sub[sub == 7] = 9
            else:
                cats[start:end] = 6
        pos = end
    if pos < len(ids):
        ids[pos:] = bos_id
        cats[pos:] = 0
        elig[pos:] = False
        if pos > 0 and ids[pos-1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < len(ids):
            ids[pos+2047::2048] = eos_id
