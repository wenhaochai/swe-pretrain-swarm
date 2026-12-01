"""Causal tool-name-conditioned token log odds; tables are fit during train.py."""
import re
import time

import numpy as np
import torch


HEADER = re.compile(rb'^\s*\{\s*"name"\s*:\s*"([a-zA-Z0-9_.-]{1,96})"\s*,\s*"arguments"\s*:\s*')


def runs(ids,tok):
    enter = tok.token_to_id('<tool_call>'); close = tok.token_to_id('</tool_call>')
    marks = np.flatnonzero((ids==enter)|(ids==close)|(ids==tok.eos_id)|(ids==tok.token_to_id('<|eot_id|>')))
    for j,at in enumerate(marks):
        if ids[at]!=enter: continue
        end = int(marks[j+1]) if j+1<len(marks) else len(ids)
        buf = bytearray()
        for row in range(int(at)+1,end):
            buf.extend(tok.pb[ids[row]]); match = HEADER.match(buf)
            if match:
                yield row,end,match[1].decode('ascii')
                break
            if len(buf)>192: break


def fit(tok,toks,offs,excluded,seed):
    t0 = time.perf_counter(); v = tok.vocab_size; counts = {}; n = 0
    for d in np.random.default_rng(seed+5423).permutation(len(offs)):
        if d in excluded: continue
        lo,hi = map(int,offs[d]); ids = np.asarray(toks[lo:hi]); n += 1
        for a,b,key in runs(ids,tok):
            if key not in counts: counts[key] = np.zeros(v,np.int64)
            np.add.at(counts[key],ids[a+1:min(b+1,len(ids))],1)
        if n==128: break
    table = {}
    if counts:
        pool = sum(counts.values())+.5; pool /= pool.sum()
        for key,c in counts.items():
            p = (c+256*pool)/(c.sum()+256); table[key] = torch.tensor(.125*np.clip(np.log(p/pool),-3,3),dtype=torch.float32)
    print(f'[tool_prior] docs={n} keys={len(table)} observations={sum(int(c.sum()) for c in counts.values())} wall_s={time.perf_counter()-t0:.3f}',flush=True)
    return table


def apply(out,ids_cpu,tok,table):
    for r,ids in enumerate(ids_cpu.numpy()):
        for a,b,key in runs(ids,tok):
            if key in table: out[r,a:b].add_(table[key])
    return out
