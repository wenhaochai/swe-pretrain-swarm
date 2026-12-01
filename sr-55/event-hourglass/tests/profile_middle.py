#!/usr/bin/env python3
"""Offline, CPU-only adaptive middle-tower occupancy on Marin-packed train data.

Run: python -I profile_middle.py --windows 4096 --seed 55
Requires Python 3.9+ and NumPy; no model, network, GPU, or tokenizer training.
Output: JSON aggregates (fractions, not percentages), no session text. Uniform
sample without replacement of aligned complete windows of the original train
stream, not equal-weight sessions. Parse complete intersecting sessions before
slicing so a window may start inside a call. The fixed context grid is local to
each window: keep a token if in-call OR its zero-based index % stride == 0.
Byte shares use rendered UTF-8 (including chat markers); appended EOS has zero
bytes, but counts as a context token. Tool spans are literal, not role-filtered:
open starts the full-rate span; first byte of close ends it. Tokens straddling
a boundary use first-byte membership. Active byte share sums the source bytes
of selected tokens; call byte share counts exact span bytes. Unclosed spans end
at session end. Position occupancy is not kernel time, memory, or actual FLOPs.
"""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import numpy as np

OPEN = b'<tool_call>'
MARKER = re.compile(br'</?tool_call>')
STRIDES = (4, 6, 8)


def marin_table(path):
    raw = path.read_bytes()
    cfg = json.loads(raw)
    if cfg['model']['type'] != 'BPE' or cfg['decoder']['type'] != 'ByteLevel':
        raise ValueError('Expected a Marin byte-level BPE vocabulary')
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    missing = sorted(set(range(256)) - set(visible))
    inverse = {chr(c): c for c in visible}
    inverse.update({chr(256+i): c for i, c in enumerate(missing)})
    table = {i: bytes(inverse[c] for c in s) for s, i in cfg['model']['vocab'].items()}
    table.update({t['id']: t['content'].encode() for t in cfg['added_tokens']})
    eos = next(t['id'] for t in cfg['added_tokens'] if t['content'] == '<|end_of_text|>')
    return [table[i] for i in range(len(table))], eos, hashlib.sha256(raw).hexdigest()


def intervals(text, diagnostics):
    """Literal two-state machine. Ignore redundant tags, reset at session end."""
    start = None
    for m in MARKER.finditer(text):
        if m[0] == OPEN:
            if start is None:
                start = m.start()
            else:
                diagnostics['redundant_open'] += 1
        elif start is not None:
            yield start, m.start()
            start = None
        else:
            diagnostics['stray_close'] += 1
    if start is not None:
        diagnostics['unclosed'] += 1
        yield start, len(text)


def session_arrays(ids, table, lengths, eos, diag):
    if ids[-1] != eos:
        raise ValueError('Expected one appended EOS at end of session')
    text = b''.join(map(table.__getitem__, ids[:-1].tolist()))
    sizes = lengths[ids]
    sizes[-1] = 0  # EOS counts as context token, has no byte in sessions.jsonl.gz
    edges = np.empty(len(ids)+1, dtype=np.int64)
    edges[0] = 0
    np.cumsum(sizes, out=edges[1:])
    assert edges[-1] == len(text)
    mask = np.zeros(len(ids), dtype=bool)
    callbytes = np.zeros_like(sizes)
    for a, b in intervals(text, diag):
        lo, hi = edges[:-1].searchsorted([a, b])
        mask[lo:hi] = True  # first byte in [open start, close start)
        callbytes[lo:hi] += sizes[lo:hi]
        if edges[lo] > a:
            callbytes[lo-1] += edges[lo]-a
        if edges[hi] > b:
            callbytes[hi-1] -= edges[hi]-b
    assert np.all((0 <= callbytes) & (callbytes <= sizes))
    return sizes, callbytes, mask


def summary(x):
    keys = ('min', 'p05', 'p25', 'median', 'p75', 'p90', 'p95', 'p99', 'max')
    return dict(zip(keys, np.quantile(x, [0,.05,.25,.50,.75,.90,.95,.99,1]).tolist()))


def estimate(num, den, population):
    # Linearized ratio SE under simple random sampling of windows, with FPC.
    r = float(num.sum() / den.sum())
    se = np.std(num-r*den, ddof=1) / den.mean() * np.sqrt((1-len(num)/population)/len(num))
    return {'fraction': r, 'ci95_normal': [max(0.,r-1.96*se), min(1.,r+1.96*se)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--train', type=Path, default=Path('/data/train'))
    ap.add_argument('--tokenizer', type=Path, default=Path('/data/tokenizer/tokenizer.json'))
    ap.add_argument('--window-size', type=int, default=32768)
    ap.add_argument('--windows', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=55)
    args = ap.parse_args()
    if args.train.resolve().name != 'train':
        ap.error('expected train split directory')
    stats = json.loads((args.train/'stats.json').read_bytes())
    assert stats['split'] == 'train'
    off = np.load(args.train/'offsets.npy', allow_pickle=False)
    ids = np.memmap(args.train/'tokens.bin', mode='r', dtype='<u4')
    assert len(ids) == stats['tokens'] == off[-1,1] and off[0,0] == 0
    assert (off[:,1] > off[:,0]).all() and np.array_equal(off[1:,0],off[:-1,1])
    table, eos, sha = marin_table(args.tokenizer)
    lengths = np.array(list(map(len, table)), dtype=np.int32)
    # Verify the byte table against actual train serialization before profiling.
    with gzip.open(args.train/'sessions.jsonl.gz', 'rb') as f:
        expected = json.loads(f.readline())['text'].encode()
    assert b''.join(map(table.__getitem__, ids[:off[0,1]-1].tolist())) == expected
    W, n = args.window_size, args.windows
    if W < 1 or not 2 <= n <= len(ids)//W:
        ap.error('invalid window size/count; need at least two complete sampled windows')
    population, tail = divmod(len(ids), W)
    starts = np.sort(np.random.Generator(np.random.PCG64(args.seed)).choice(population,n,replace=False))*W
    totals = np.zeros((n, 5+2*len(STRIDES)), dtype=np.int64)
    diag = dict(redundant_open=0, stray_close=0, unclosed=0)
    sessions = 0
    prev = -1
    for i, start in enumerate(starts):
        end = start + W
        s = off[:,1].searchsorted(start, side='right')
        while s < len(off) and off[s,0] < end:
            if s != prev:
                sizes, cb, call = session_arrays(ids[off[s,0]:off[s,1]], table, lengths, eos, diag)
                prev = s
                sessions += 1
            l, r = max(start,off[s,0]), min(end,off[s,1])
            sl = slice(l-off[s,0], r-off[s,0])
            sz, b, m = sizes[sl], cb[sl], call[sl]
            c = m.sum()
            totals[i,:5] += [r-l, sz.sum(), c, b.sum(), np.count_nonzero((b>0)&(b<sz))]
            for j, stride in enumerate(STRIDES):
                grid = slice((start-l)%stride, None, stride)
                noncall = ~m[grid]
                totals[i,5+2*j] += c + noncall.sum()
                totals[i,6+2*j] += sz[m].sum() + sz[grid][noncall].sum()
            s += 1
    tokens, byt, calls, cb, mixed = totals[:,:5].T
    assert np.all(tokens == W)
    out = dict(seed=args.seed, window_size=W, population_windows=population,
               omitted_final_tokens=tail, windows=n, intersected_sessions=sessions,
               tokenizer_sha256=sha, sample_tokens=int(tokens.sum()), sample_text_bytes=int(byt.sum()),
               sampled_call_tokens=int(calls.sum()), sampled_call_bytes=int(cb.sum()),
               boundary_mixed_tokens=int(mixed.sum()), diagnostics_whole_intersected_sessions=diag,
               call_token_share=estimate(calls,tokens,population), call_byte_share=estimate(cb,byt,population),
               window_call_token_fractions=summary(calls/tokens), window_call_byte_fractions=summary(cb/byt),
               fraction_windows_no_calls=float(np.mean(calls==0)), strides={})
    for j, stride in enumerate(STRIDES):
        active, activebytes = totals[:,5+2*j:7+2*j].T
        out['strides'][stride] = dict(active_token_share=estimate(active,tokens,population),
            active_text_byte_share=estimate(activebytes,byt,population), mean_positions=float(active.mean()),
            window_positions=summary(active), window_active_fractions=summary(active/tokens),
            phase_average_token_fraction=float((calls+(tokens-calls)/stride).sum()/tokens.sum()))
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
