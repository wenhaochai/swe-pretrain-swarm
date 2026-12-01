"""Reproduce the CPU selection-bias check for the 520-document smoke recipe.

python -I check_sampling.py /path/to/520-doc/checkpoint /data
The model must have been fit from scratch with max_steps=2, batch=26,
seed=0, tok_fit_docs=20, dyn_eval=0, and the smoke options in the forum.
Do not package this diagnostic or its inputs into a submission.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent / 'recipe'), '/task']
import model
import train
from confidence import apply_window
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans


def main(checkpoint, root):
    torch.set_num_threads(2)
    m = model.load(checkpoint, torch.device('cpu'))
    m.confidence_mix = False
    ts, offs = train.load_source_tokens(root / 'train')
    src = train.SourceDecoder(root / 'tokenizer/tokenizer.json')
    exclude = set(np.linspace(0,len(offs)-1,520,dtype=np.int64))
    exclude.update(np.random.default_rng(1337).choice(len(offs),40,replace=False))
    rng = np.random.default_rng(5407)
    enter = m.tok.token_to_id('<tool_call>')
    resets = {m.tok.token_to_id('</tool_call>'),m.eot_id,m.eos_id}
    records = []
    for d in range(320,352):
        if d in exclude: continue
        text = src.decode_body(ts,*map(int,offs[d]))[0]
        spans = tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
        nb = span_bytes(text,spans)
        if not nb: continue
        ids = np.array(m.tokenize(text))
        idx = np.flatnonzero(model_output_mask(text,np.array(m.token_offsets(text)),spans))
        idx = idx[idx>0]
        if not len(idx): continue
        sample = rng.choice(idx,min(16,len(idx)),replace=False)
        bits = np.zeros(2); changed = 0
        for k in sample:
            x = torch.tensor(ids[max(0,k-255):k]); y = ids[k]
            logits = m.logits(x[None])[0]
            p = -logits[-1].log_softmax(-1)[y].item()
            apply_window(logits,x,x.tolist(),enter,resets)
            q = -logits[-1].log_softmax(-1)[y].item()
            bits += [p,q]; changed += int(abs(p-q)>1e-5)
        bits *= len(idx)/len(sample)/math.log(2)
        records.append([*bits,nb,len(sample),changed])
    rows = np.asarray(records); base,mix,nb,n,changed = rows.sum(0)
    boot = np.random.default_rng(5411).integers(len(rows),size=(2000,len(rows)))
    bs = rows[boot].sum(1); ci = np.quantile((bs[:,0]-bs[:,1])/bs[:,2],[.025,.975])
    print(f'docs={len(rows)} samples={n:.0f} changed={changed:.0f} bytes={nb:.0f} '
          f'baseline={base/nb:.8f} mix={mix/nb:.8f} gain={(base-mix)/nb:.8f} '
          f'session_bootstrap_95={ci.tolist()}')


if __name__ == '__main__':
    main(sys.argv[1],Path(sys.argv[2]))
