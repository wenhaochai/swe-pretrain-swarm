"""CPU-only frozen checkpoint diagnostic. No tables are serialized.
python -I pilot.py /path/to/outcome-source /path/to/16-step-checkpoint /data [eval_start]
"""
import gzip
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import torch

HEADER = re.compile(rb'^\s*\{\s*"name"\s*:\s*"([a-zA-Z0-9_.-]{1,96})"\s*,\s*"arguments"\s*:\s*')


def keys(ids,tok):
    """Yield a key for predicting the next token, never using later bytes."""
    enter = tok.token_to_id('<tool_call>'); resets = {tok.token_to_id('</tool_call>'),tok.eos_id,tok.token_to_id('<|eot_id|>')}
    buf = None; key = None
    for t in ids:
        if t == enter:
            buf = bytearray(); key = None
        elif t in resets:
            buf = key = None
        elif buf is not None:
            buf.extend(tok.pb[t]); m = HEADER.match(buf)
            if m:
                key = m[1]; buf = None
            elif len(buf)>192:
                buf = None
        yield key


def main(src,checkpoint,root,start):
    sys.path[:0] = [src,'/task']; import model
    from nanotb.score import assistant_spans,tool_call_spans,tool_args_spans,model_output_mask,span_bytes
    torch.set_num_threads(2); r = model.load(checkpoint,torch.device('cpu')); tok = r.tok; v = tok.vocab_size
    rng = np.random.default_rng(5423); counts = {}; records = []; odds = {}
    n = len(np.load(root/'train/offsets.npy',mmap_mode='r')); skip = set(np.linspace(0,n-1,480,dtype=np.int64))
    pre = set(np.random.default_rng((0,9911)).choice(n,64,replace=False)); avail = np.array([i for i in range(n) if i not in pre]); skip.update(avail[np.random.default_rng(1337).choice(len(avail),40,replace=False)])
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,start+32)):
            if i>=128 and (i<start or i in skip): continue
            text = json.loads(line)['text']; ids = r.tokenize(text)
            if i<128:
                for key,y in zip(keys(ids,tok),ids[1:]):
                    if key is None: continue
                    if key not in counts: counts[key] = np.zeros(v)
                    counts[key][y] += 1
                continue
            if not odds:
                pool = sum(counts.values())+.5; pool /= pool.sum()
                for key,c in counts.items():
                    p = (c+256*pool)/(c.sum()+256); odds[key] = torch.tensor(.125*np.clip(np.log(p/pool),-3,3),dtype=torch.float32)
            spans = assistant_spans(text); calls = tool_call_spans(text,spans); args = tool_args_spans(text,calls); off = np.array(r.token_offsets(text))
            idx = np.flatnonzero(model_output_mask(text,off,spans) & model_output_mask(text,off,calls) & model_output_mask(text,off,args)); idx = idx[idx>0]
            if not len(idx): continue
            sample = rng.choice(idx,min(16,len(idx)),replace=False); bits = np.zeros(3); active = 0
            for k in sample:
                x = ids[max(0,k-255):k]; key = list(keys(x,tok))[-1]; row = r.logits(torch.tensor([x]))[0,-1]
                shifted = row; row0 = -row.log_softmax(-1)[ids[k]].item(); placebo = row0
                if key in odds:
                    shifted = row+odds[key]; active += 1
                    # Expected loss of choosing a uniformly random incorrect known tool.
                    wrong = [-(row+bias).log_softmax(-1)[ids[k]].item() for name,bias in odds.items() if name!=key]
                    placebo = np.mean(wrong) if wrong else row0
                bits += np.array([row0,-shifted.log_softmax(-1)[ids[k]].item(),placebo])/math.log(2)
            records.append([*(bits*len(idx)/len(sample)),span_bytes(text,args),len(sample),active])
    g = np.array(records); a,b,w,n,s,act = g.sum(0); rep = g[np.random.default_rng(5424).integers(len(g),size=(2000,len(g)))].sum(1)
    ci = np.quantile((rep[:,0]-rep[:,1])/rep[:,3],[.025,.975])
    pair = np.quantile((rep[:,2]-rep[:,1])/rep[:,3],[.025,.975])
    print(f'train_keys={len(counts)} docs={len(g)} samples={s:.0f} active={act:.0f} bytes={n:.0f} base={a/n:.7f} odds={b/n:.7f} wrong={w/n:.7f} gain={(a-b)/n:.7f} CI={ci.tolist()} wrong_minus_right_CI={pair.tolist()}')


if __name__ == '__main__':
    main(sys.argv[1],sys.argv[2],Path(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 448)
