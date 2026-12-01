"""Train-only paired diagnostic for fixed-share confidence experts, outside recipe/.

Usage: python -I check_switch.py CHECKPOINT /data
Uses the same reduced model as check_sampling.py, on a different session block.
"""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent / 'recipe'), '/task']
import model
import train
from confidence import call_ranges
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, span_bytes, model_output_mask


def losses(rows, next_ids):
    # Only the observed token's probability is needed from each expert. Row t
    # may update the mixture for t+1, never its own weights.
    sel = rows.gather(1,next_ids[:,None])[:,0]
    lp = torch.stack([s*sel - torch.logsumexp(rows*s,1) for s in (.85,1.,1.15)],1).double().numpy()
    prior = np.array([.125,.75,.125]); w = prior.copy()
    for l in lp[:-1]:
        post = w * np.exp(l-l.max()); post /= post.sum()
        w = (63*post+prior)/64
    static = np.log(prior) + lp[:-1].sum(0)
    static -= np.logaddexp.reduce(static)
    return -np.array([lp[-1,1], np.logaddexp.reduce(static+lp[-1]), np.logaddexp.reduce(np.log(w)+lp[-1])])/math.log(2)


def main(checkpoint, root, start=352):
    torch.set_num_threads(2)
    m = model.load(checkpoint, torch.device('cpu')); m.confidence_mix = False
    ts, offs = train.load_source_tokens(root/'train'); src = train.SourceDecoder(root/'tokenizer/tokenizer.json')
    exclude = set(np.linspace(0,len(offs)-1,520,dtype=np.int64)) | set(np.random.default_rng(1337).choice(len(offs),40,replace=False))
    rng = np.random.default_rng(5408); records = []
    enter = m.tok.token_to_id('<tool_call>'); resets = {m.tok.token_to_id('</tool_call>'),m.eot_id,m.eos_id}
    for d in range(start,start+32):
        if d in exclude: continue
        text = src.decode_body(ts,*map(int,offs[d]))[0]; off = np.array(m.token_offsets(text))
        spans = assistant_spans(text); calls = tool_call_spans(text,spans); args = tool_args_spans(text,calls)
        idx = np.flatnonzero(model_output_mask(text,off,spans) & model_output_mask(text,off,calls) & model_output_mask(text,off,args)); idx = idx[idx>0]
        if not len(idx): continue
        ids = torch.tensor(m.tokenize(text)); sample = rng.choice(idx,min(16,len(idx)),replace=False); bits = np.zeros(3); active = 0
        for k in sample:
            x = ids[max(0,k-255):k]; rows = m.logits(x[None])[0]
            ranges = list(call_ranges(x.tolist(),enter,resets))
            if ranges and ranges[-1][1] == len(x):
                begin = ranges[-1][0]; bits += losses(rows[begin:],ids[k-len(x)+begin+1:k+1]); active += 1
            else:
                bits += -rows[-1].log_softmax(0)[ids[k]].item()/math.log(2)
        records.append([*(bits*len(idx)/len(sample)),span_bytes(text,args),len(sample),active])
    records = np.array(records); a,b,c,n,t,active = records.sum(0)
    sums = records[np.random.default_rng(5412).integers(len(records),size=(2000,len(records)))].sum(1)
    ci = np.quantile((sums[:,1]-sums[:,2])/sums[:,3],[.025,.975])
    print(f'docs={len(records)} samples={t:.0f} active={active:.0f} bytes={n:.0f} base={a/n:.8f} static={b/n:.8f} switch={c/n:.8f} switch_gain_over_static_ci={ci.tolist()}')


if __name__ == '__main__':
    main(sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 352)
