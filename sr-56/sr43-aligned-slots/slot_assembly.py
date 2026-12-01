"""Write one sr-43 packed bin into initialized-or-reused caller-owned rows."""


def assemble_into(toks, cats_mmap, segs, ids, cats, elig, bos_id, eos_id, bos_align=False):
    pos = 0
    for sid, lo, hi, sf in segs:
        n = hi - lo
        end = pos + n
        dest = pos
        if bos_align and sf > 0 and n >= 2 and toks[lo] != bos_id:
            ids[pos] = bos_id
            dest += 1
            hi -= 1
        ids[dest:end] = toks[lo:hi]
        start = min(dest + sf, end)
        cats[pos:start] = 0
        elig[pos:start] = False
        if start < end:
            cats[start:end] = cats_mmap[lo + sf:hi] if sid >= 0 else 6
            elig[start:end] = True
        pos = end
    if pos < len(ids):
        ids[pos:] = bos_id
        cats[pos:] = 0
        elig[pos:] = False
        if pos > 0 and ids[pos - 1] != eos_id:
            ids[pos] = eos_id
            pos += 1
        if pos + 2048 < len(ids):
            ids[pos + 2047::2048] = eos_id
