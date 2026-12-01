"""Deployment-path paired test on reduced sr-30 model, using judge window geometry.
python -I check_integrated.py /path/to/2-step/cpu/checkpoint /data 512
Only for the exact smoke configuration in attempt.json. Never packaged.
"""
import gzip
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'), '/task']
import model
from nanotb.bpb import plan
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def main(checkpoint,root,start):
    torch.set_num_threads(2); r = model.load(checkpoint,torch.device('cpu'))
    n = len(np.load(root/'train/offsets.npy',mmap_mode='r'))
    skip = set(np.linspace(0,n-1,96,dtype=np.int64)); pre = set(np.random.default_rng((0,9911)).choice(n,128,replace=False))
    avail = np.array([i for i in range(n) if i not in pre]); skip.update(avail[np.random.default_rng(1337).choice(len(avail),40,replace=False)])
    rng = np.random.default_rng(5425); records = []
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(itertools.islice(f,start+32)):
            if i<start or i in skip: continue
            text = json.loads(line)['text']; ids = r.tokenize(text); off = np.array(r.token_offsets(text))
            spans = assistant_spans(text); calls = tool_call_spans(text,spans); args = tool_args_spans(text,calls)
            idx = np.flatnonzero(model_output_mask(text,off,spans) & model_output_mask(text,off,calls) & model_output_mask(text,off,args)); idx = idx[idx>0]
            if not len(idx): continue
            sample = np.sort(rng.choice(idx,min(16,len(idx)),replace=False)); bits = np.zeros(2); changed = 0; targets = 0
            for lo,hi,s,prepend in plan(len(ids),r.context-int(r.bos_id is not None),r.bos_id,ids[0]):
                ix = sample[(sample>=s)&(sample<hi)]
                if not len(ix): continue
                x = torch.tensor(([r.bos_id] if prepend else [])+ids[lo:hi])[None]; pos = ix-lo+int(prepend)-1; y = np.array(ids[lo:hi])[ix-lo]
                p = r._base_logits(x)[0,pos].log_softmax(-1)[torch.arange(len(y)),y]; q = r.logits(x)[0,pos].log_softmax(-1)[torch.arange(len(y)),y]
                bits -= np.array([p.sum().item(),q.sum().item()])/math.log(2); changed += int(((q-p).abs()>1e-6).sum()); targets += len(y)
            assert targets==len(sample)
            records.append([*(bits*len(idx)/len(sample)),span_bytes(text,args),len(sample),changed])
    rows = np.array(records); a,b,n,s,c = rows.sum(0); rep = rows[np.random.default_rng(5426).integers(len(rows),size=(2000,len(rows)))].sum(1); ci = np.quantile((rep[:,0]-rep[:,1])/rep[:,2],[.025,.975])
    print(f'docs={len(rows)} samples={s:.0f} changed={c:.0f} bytes={n:.0f} parent={a/n:.7f} prior={b/n:.7f} gain={(a-b)/n:.7f} CI={ci.tolist()}')


if __name__=='__main__': main(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]))
