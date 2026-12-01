"""Local diagnostic for the 16-step reduced checkpoint; never included in submission.

python -I check_postpointer.py /path/to/16-step/checkpoint /data
"""
import gzip
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), '/task']
import model
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def main(checkpoint, root, trunk_only=False):
    torch.set_num_threads(2)
    runner = model.load(checkpoint, torch.device('cpu'))
    if trunk_only:
        del runner.pointer
        runner.bonus = None
    # Mirror the reduced recipe's corpus, and conservatively exclude all BPE candidates.
    n = len(np.load(root/'train/offsets.npy', mmap_mode='r'))
    skip = set(np.linspace(0,n-1,480,dtype=np.int64))
    pre = set(np.random.default_rng((0,9911)).choice(n,64,replace=False))
    avail = np.array([i for i in range(n) if i not in pre])
    skip.update(avail[np.random.default_rng(1337).choice(len(avail),40,replace=False)])
    rng = np.random.default_rng(5416); records = []
    with gzip.open(root/'train/sessions.jsonl.gz','rt') as f:
        for i, line in enumerate(itertools.islice(f,448)):
            if i<416 or i in skip: continue
            doc = json.loads(line); text = doc['text']; y = doc.get('resolved')
            if y not in (0,1): continue
            spans = assistant_spans(text); calls = tool_call_spans(text,spans); args = tool_args_spans(text,calls)
            off = np.asarray(runner.token_offsets(text)); ids = torch.tensor(runner.tokenize(text))
            idx = np.flatnonzero(model_output_mask(text,off,spans) & model_output_mask(text,off,calls) & model_output_mask(text,off,args)); idx = idx[idx>0]
            if not len(idx): continue
            sample = rng.choice(idx,min(16,len(idx)),replace=False); bits = np.zeros(3)
            for k in sample:
                x = ids[max(0,k-255):k][None]; target = ids[k]
                for j,control in enumerate([1.,0.,-1.]):
                    runner.model.c['success_control'] = control
                    bits[j] -= runner.logits(x)[0,-1].log_softmax(0)[target].item()/math.log(2)
            records.append([y,*(bits*len(idx)/len(sample)),span_bytes(text,args),len(sample)])
    arr = np.asarray(records)
    for label in [0,1,None]:
        g = arr if label is None else arr[arr[:,0]==label]; total = g.sum(0); bpbs = total[1:4]/total[4]
        rep = g[np.random.default_rng(5417).integers(len(g),size=(2000,len(g)))].sum(1)
        ci = np.quantile((rep[:,1]-rep[:,2])/rep[:,4],[.025,.975])
        print(f'label={label} docs={len(g)} samples={total[5]:.0f} bytes={total[4]:.0f} plus/zero/minus={bpbs.tolist()} plus_minus_neutral_CI={ci.tolist()}')


if __name__ == '__main__':
    main(sys.argv[1],Path(sys.argv[2]),sys.argv[3:]==['--trunk-only'])
