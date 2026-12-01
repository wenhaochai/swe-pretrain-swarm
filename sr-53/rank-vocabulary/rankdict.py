"""A prefix-dependent many-to-one map of output classes, not a retokenization.

Ranks cover recent distinct successors of a canonically equal prefix and recent
identifier fragments. Each candidate is unique. Marginalize each rank and literal into one token,
preserving probability mass. No additional vocabulary projection is needed.
"""
import numpy as np

R = 48


def lexical_mask(tok):
    return np.array([bool(b.strip()) and (b.strip()[:1].isalpha() or b.strip()[:1] == b'_')
                     and all(c == 95 or 48 <= c <= 57 or 65 <= c <= 90 or 97 <= c <= 122
                             for c in b.strip()) for b in tok.pb], dtype=bool)


def active_rows(x, enter, leave, eot):
    pos = np.arange(len(x)) + 1
    start = np.maximum.accumulate(np.where(x == enter, pos, 0))
    stop = np.maximum.accumulate(np.where((x == leave) | (x == eot), pos, 0))
    return np.flatnonzero(start > stop)


def candidates(x, rows, canon, lex, escape, rank0):
    n = len(x)
    if not len(rows):
        return np.empty((0, R), dtype=np.int32)
    cx = canon[x].astype(np.int64)
    # Key hashes end at index i. Stable sorting makes all members preceding
    # a query chronological, invariant to all continuations of the prefix.
    fs = []
    h = cx + 1
    for width, count in [(1, 12), (2, 8), (3, 0), (4, 4)]:
        if width > 1:
            h = h * 1000003
            h[width-1:] += cx[:n-width+1] + 1 if width <= n else 0
        if not count:
            continue
        order = np.argsort(h, kind='stable')
        inverse = np.empty_like(order); inverse[order] = np.arange(n)
        rr = inverse[rows, None] - np.arange(1, count+1)
        src = order[np.maximum(rr, 0)]
        match = (rr >= 0) & (h[src] == h[rows, None]) & (src >= width-1) & (src < rows[:,None])
        emissions = x[np.minimum(src+1, n-1)]
        fs.append(np.where(match, emissions, -1))
        if width >= 2:
            fs.append(np.where(match, escape[emissions], -1))
    # Lexical recency independent of suffix equality lets the LM predict nearby
    # variables even when their new syntactic context differs from their source.
    lx = np.flatnonzero(lex[x]); terms = np.full((len(rows), 36), -1, dtype=np.int64)
    if len(lx):
        idx = np.searchsorted(lx, rows, side='right')[:,None] - np.arange(1, terms.shape[1]+1)
        terms = np.where(idx>=0, x[lx[idx.clip(min=0)]], -1)
    # Stable unique within each group, retain fixed slot meanings. Cross-group
    # duplicates retain only the most specific slot, with no candidate collision.
    out = np.full((len(rows), R), -1, dtype=np.int32)
    for offset, group, lim in [(0, np.column_stack(fs[-2:]), 8), (8, np.column_stack(fs[1:3]), 10),
                               (18, fs[0], 10), (28, terms, 20)]:
        c = np.zeros(len(rows),dtype=np.int32)
        for v in group.T:
            keep = (v>=0) & (v<rank0) & (c<lim) & ~(out[:,:offset+lim] == v[:,None]).any(axis=1)
            ix = np.flatnonzero(keep)
            out[ix, offset+c[ix]] = v[ix]; c[ix] += 1
    return out


def maps(ids, starts, tables):
    canon, lex, escape, enter, leave, eot, rank0 = tables
    rows, words = [], []
    for a, b in zip(starts[:-1], starts[1:]):
        x = ids[a:b]
        ix = active_rows(x, enter, leave, eot)
        if len(ix):
            rows.append(a+ix); words.append(candidates(x, ix, canon, lex, escape, rank0))
    return (np.concatenate(rows), np.concatenate(words)) if rows else (np.empty(0, np.int64), np.empty((0,R), np.int32))


def tables(tok, canon):
    import model as M
    escape = np.arange(tok.vocab_size)
    for i, b in enumerate(tok.pb):
        if b:
            escape[i] = tok.mergeable_ranks.get(M.rfc8259_escape_bytes(tok.pb[canon[i]]), i)
    return (canon, lexical_mask(tok), escape, tok.token_to_id('<tool_call>'), tok.token_to_id('</tool_call>'),
            tok.token_to_id('<|eot_id|>'), tok.vocab_size-R)


def targets(base, rows, words, rank0):
    y = base.copy()
    i, j = np.where(words == base[rows, None]); y[rows[i]] = rank0+j
    return y


def unpermute(logits, rows, words, rank0):
    import torch
    for a in range(0, len(rows), 1024):
        m = words[a:a+1024]; i,j = np.where(m>=0)
        # Disjoint aliases; move each active rank mass to its literal token.
        row = torch.as_tensor(rows[a:a+1024][i], device=logits.device)
        ids = torch.as_tensor(m[i,j].astype(np.int64), device=logits.device)
        rank = torch.as_tensor(j+rank0,device=logits.device)
        v = logits[row, ids]; r = logits[row,rank]
        logits[row,ids] = torch.logaddexp(r, v); logits[row,rank] = -1e4
    return logits


def diagnose(model, tok, toks, cats, offs, docs, tables_, rank, world):
    import torch
    import torch.distributed as dist
    import model as M
    dev = model.embed.weight.device
    T = model.c['seq_len']; rope = M.rope_tables(T, model.c['rope_dim'], model.c['rope_theta'], dev)
    stat = torch.zeros(5, dtype=torch.float64, device=dev)
    with torch.no_grad():
        for d in docs[rank::world]:
            a,b = map(int,offs[d]); a = max(a,b-T)
            x = np.array(toks[a:b],dtype=np.int64)
            tags=np.array(cats[a+1:b]); qry=np.flatnonzero((tags==6)|(tags==7))
            if not len(qry): continue
            ids=torch.from_numpy(x).to(dev); cu,mx,pos,dk=M.doc_boundaries_and_pos(ids[None],tok.eos_id)
            h=model.hidden(ids,rope[0][pos],rope[1][pos],dk,cu,mx,log_pos=torch.log1p(pos.float()/16.),sink_local=(~dk)|(ids==tables_[-2]))
            y=np.roll(x,-1); rows,words=maps(x,np.array([0,len(x)]),tables_); yr=targets(y,rows,words,tables_[-1]); W=model.lm_head.weight.to(h.dtype)
            for p in range(0,len(qry),1024):
                ix=qry[p:p+1024]; target=torch.tensor(y[ix],device=dev); rr=torch.tensor(yr[ix],device=dev); hit=(rr!=target)
                lg=(h[torch.as_tensor(ix,device=dev)]@W.T).float(); z=lg.gather(1,target[:,None]).flatten(); alt=lg.gather(1,rr[:,None]).flatten().masked_fill(~hit,-torch.inf)
                zm=torch.logaddexp(z,alt); lm=lg.logsumexp(-1)-zm; # full two-route nll
                lit=lg[:,:tables_[-1]].logsumexp(-1)-z  # condition on literal-only classes
                stat+=torch.stack((lm.sum(),lit.sum(), (alt-zm).exp().sum(),hit.sum(),torch.tensor(tok.pb_lens[y[ix]].sum(),device=dev)))
    if world>1: dist.all_reduce(stat)
    if rank==0:
        m,l,p,h,b=stat.tolist(); print(f'[train-held-rank] mixed_bpb={m/(max(1,b)*np.log(2)):.6f} literal_only_same_trunk_bpb={l/(max(1,b)*np.log(2)):.6f} rank_posterior_given_hit={p/max(1,h):.4f} eligible_hits={h:.0f} arg_bytes={b:.0f}',flush=True)
