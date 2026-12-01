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


def main(checkpoint,root,start,confidence_dir=None):
    if confidence_dir is not None:
        sys.path.append(confidence_dir)
        from confidence import apply_window
        from tool_prior import apply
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
            sample = np.sort(rng.choice(idx,min(16,len(idx)),replace=False)); bits = np.zeros(4 if confidence_dir else 2); changed = 0; targets = 0
            for lo,hi,s,prepend in plan(len(ids),r.context-int(r.bos_id is not None),r.bos_id,ids[0]):
                ix = sample[(sample>=s)&(sample<hi)]
                if not len(ix): continue
                x = torch.tensor(([r.bos_id] if prepend else [])+ids[lo:hi])[None]; pos = ix-lo+int(prepend)-1; y = np.array(ids[lo:hi])[ix-lo]
                base = r._base_logits(x)
                def loss(z): return z[0,pos].log_softmax(-1)[torch.arange(len(y)),y]
                p = loss(base)
                if confidence_dir:
                    shifted = apply(base.clone(),x,r.tok,r.tool_prior); q = loss(shifted)
                    def mix(z):
                        apply_window(z[0],x[0],x[0].tolist(),r.tok.token_to_id('<tool_call>'),{r.tok.token_to_id('</tool_call>'),r.eot_id,r.eos_id})
                        return loss(z)
                    arms = (p,q,mix(base),mix(shifted))
                else:
                    q = loss(r.logits(x)); arms = (p,q)
                bits -= np.array([arm.sum().item() for arm in arms])/math.log(2); changed += int(((q-p).abs()>1e-6).sum()); targets += len(y)
            assert targets==len(sample)
            records.append([*(bits*len(idx)/len(sample)),span_bytes(text,args),len(sample),changed])
    rows = np.array(records); sums = rows.sum(0); a,b = sums[:2]; n,s,c = sums[-3:]; rep = rows[np.random.default_rng(5426).integers(len(rows),size=(2000,len(rows)))].sum(1); ci = np.quantile((rep[:,0]-rep[:,1])/rep[:,-3],[.025,.975])
    if confidence_dir:
        print('bpb [base,prior,mix,prior_then_mix]',(sums[:4]/n).tolist())
        for i,j in [(0,2),(1,3),(2,3)]:
            print(f'gain_{i}_minus_{j}={(sums[i]-sums[j])/n:.7f}', 'ci=',np.quantile((rep[:,i]-rep[:,j])/rep[:,-3],[.025,.975]).tolist())
    print(f'docs={len(rows)} samples={s:.0f} changed={c:.0f} bytes={n:.0f} parent={a/n:.7f} prior={b/n:.7f} gain={(a-b)/n:.7f} CI={ci.tolist()}')


if __name__=='__main__': main(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]),*sys.argv[4:])
