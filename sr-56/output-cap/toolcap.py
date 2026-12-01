import os
import numpy as np
import torch.distributed as dist


def cut_spans(ids, tagger, tool_role, cap):
    if len(ids) <= cap or not tool_role or not tagger.enabled:
        return []
    heads = np.flatnonzero(ids == tagger.sh_id)
    ends = np.flatnonzero(ids == tagger.eot_id)
    cuts = []
    for i, p in enumerate(heads):
        p = int(p)
        if not tagger._match_role(ids, p, tool_role, tagger.eh_id):
            continue
        k = np.searchsorted(ends, p)
        if k == len(ends):
            continue
        end = int(ends[k]); start = p + len(tool_role) + 2
        if i + 1 < len(heads) and end >= heads[i + 1]:
            continue
        if end - start > cap + 64:
            cuts.append((start + cap // 2, end - cap // 2))
    return cuts


def training_view(toks, cats, orig_offsets, session_hash, ctok, tagger, tmp, rank, world, cap=768):
    # Keep original arrays for pointer fitting and validation. Each rank writes non-overlapping slots.
    paths = [os.path.join(tmp, 'capped.' + ext) for ext in ('u16', 'u8', 'i64')]
    sizes = [len(toks) * 2, len(toks), len(orig_offsets) * 16]
    if rank == 0:
        for path, size in zip(paths, sizes):
            with open(path, 'wb') as f:
                f.truncate(size)
    if world > 1:
        dist.barrier()
    xt = np.memmap(paths[0], np.uint16, 'r+'); xc = np.memmap(paths[1], np.uint8, 'r+')
    offs = np.memmap(paths[2], np.int64, 'r+', shape=orig_offsets.shape)
    role = ctok.encode('tool'); mark = np.array(ctok.encode('\n[...]\n'), dtype=np.uint16)
    j0, j1 = len(offs) * rank // world, len(offs) * (rank + 1) // world
    for j in range(j0, j1):
        a, b = map(int, orig_offsets[j]); ptr = a; prev = a
        cuts = cut_spans(toks[a:b], tagger, role, cap) if int(session_hash[j]) % 4 != 0 else []
        for u, v in cuts:
            u += a; v += a
            n = u - prev
            xt[ptr:ptr+n] = toks[prev:u]; xc[ptr:ptr+n] = cats[prev:u]; ptr += n
            xt[ptr:ptr+len(mark)] = mark; xc[ptr:ptr+len(mark)] = 0; ptr += len(mark)
            prev = v
        n = b - prev
        xt[ptr:ptr+n] = toks[prev:b]; xc[ptr:ptr+n] = cats[prev:b]
        offs[j] = (a, ptr+n)
    if world > 1:
        dist.barrier()
    if rank == 0:
        old = orig_offsets[:, 1] - orig_offsets[:, 0]; new = offs[:, 1] - offs[:, 0]
        print(f'[toolcap] {int((old!=new).sum())}/{len(old)} sessions shorter; {(1.0-new.sum()/max(1,old.sum())):.4%} tokens removed', flush=True)
    return xt, xc, offs
