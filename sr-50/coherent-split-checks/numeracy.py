"""Stratify held-TRAIN argument losses, with lexical classes fixed before evaluation."""
import argparse
from collections import defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch


def fresh_indices(first, n):
    seen = set()
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt') as f:
        for i, line in enumerate(f):
            key = json.loads(line).get('repo_key')
            if not key or key in seen:
                continue
            seen.add(key)
            if i >= first:
                yield i
                n -= 1
                if n == 0:
                    return
    if n:
        raise ValueError('not enough distinct repositories')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code', required=True, type=Path)
    p.add_argument('--ckpt', required=True, type=Path)
    p.add_argument('--first', type=int, default=704)
    p.add_argument('--repos', type=int, default=32)
    args = p.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    import train as tr
    from nanotb.appl import decode_offsets
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes

    torch.set_num_threads(1)
    model = tr.M.load(str(args.ckpt), torch.device('cpu'))
    tok = tr.M.CopyTikTok.load(str(args.ckpt/'custom_tok.json'))
    data, offsets = tr.load_source_tokens('/data/train')
    decoder = tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    numbers = np.array([int(b) if b.isdigit() and len(b)<=8 else -1 for b in tok.pb])
    decimal_ids = torch.from_numpy(np.flatnonzero(numbers >= 0))
    contains = np.array([any(48 <= ch <= 57 for ch in b) for b in tok.pb])
    stats = defaultdict(lambda: np.zeros(2))
    bytes_total = 0
    with torch.inference_mode():
        for doc in fresh_indices(args.first, args.repos):
            lo,hi = offsets[doc]
            text = decoder.decode_body(data,max(lo,hi-2048),hi)[0]
            a = assistant_spans(text); c = tool_call_spans(text,a); g = tool_args_spans(text,c)
            if not g:
                continue
            ids = np.array(tok.encode(text)); off = decode_offsets(model,ids.tolist(),text)
            assert off is not None
            mask = model_output_mask(text,off,a) & model_output_mask(text,off,c) & model_output_mask(text,off,g)
            bytes_total += span_bytes(text,g)
            for j in range(1,len(ids),128):
                end = min(j+128,len(ids)); start = max(0,end-256)
                ix = np.flatnonzero(mask[j:end]) + j
                if not len(ix):
                    continue
                x = torch.from_numpy(ids[start:end]); pos = torch.from_numpy(ix-start-1)
                logits = model.logits(x[None])[0,pos]
                losses = torch.nn.functional.cross_entropy(logits,x[pos+1],reduction='none').numpy()/math.log(2)
                dec_nll = (logits.logsumexp(-1) - logits.index_select(-1,decimal_ids).logsumexp(-1)).numpy()/math.log(2)
                for i,loss,entry in zip(ix,losses,dec_nll):
                    row = np.array([1,loss]); stats['all'] += row
                    t = ids[i]; value = numbers[t]
                    if not contains[t]:
                        continue
                    stats['contains_digit'] += row
                    if value < 0:
                        continue
                    stats['decimal_token'] += row
                    stats['decimal_category_cost'] += [1, entry]
                    stats['decimal_value_given_category'] += [1, loss-entry]
                    prefix = numbers[ids[start:i]]; prefix = prefix[prefix>=0]
                    if not len(prefix):
                        stats['no_prior_decimal_token'] += row
                    else:
                        gap = int(np.min(np.abs(prefix-value)))
                        label = 'exact_value' if gap==0 else ('within_10' if gap<=10 else 'farther')
                        stats[label] += row
    print('total argument bytes', bytes_total)
    for key in sorted(stats):
        count,bits=stats[key]; print(key,'tokens',int(count),'bits',round(bits,2),'contribution_bpb',round(bits/bytes_total,7))


if __name__ == '__main__':
    main()
