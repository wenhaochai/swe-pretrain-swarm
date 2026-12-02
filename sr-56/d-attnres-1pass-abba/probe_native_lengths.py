"""Do medium-call sampling gains transfer to shorter and longer calls in fresh repos?"""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from probe_native_windows import (Codec, assistant_spans, decode_offsets, fit_model, measure,
                                  model_output_mask, samples, span_bytes, tool_args_spans, tool_call_spans)


def panels(codec, exclude, count=16):
    result = []
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            repo = row.get('repo_key') or row.get('repo')
            if not repo or repo in exclude or hashlib.sha256(repo.encode()).digest()[0] % 4:
                continue
            text = row['text']
            calls = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
            candidates = [(s, span_bytes(text, [s])) for s in calls]
            short = next(((s,n) for s,n in candidates if 1 <= n <= 128), None)
            long = next(((s,n) for s,n in candidates if 1024 <= n <= 4096), None)
            if short is None or long is None:
                continue
            ids = codec.tok.encode(text, add_special_tokens=False).ids
            off = decode_offsets(codec, ids, text)
            assert off is not None
            pair = []
            for span, size in (short,long):
                idx = np.flatnonzero(model_output_mask(text, off, [span]))
                if not len(idx) or idx[0] < 32:
                    break
                lo, end = int(idx[0]), int(idx[-1])+1
                blocks = [(torch.tensor(ids[i-32:min(i+32,end)]),32) for i in range(lo,end,32)]
                assert sum(len(x)-s for x,s in blocks) == len(idx)
                pair.append((blocks, len(idx), size))
            if len(pair) == 2:
                result.append(pair)
                exclude.add(repo)
                if len(result) == count:
                    return result
    raise RuntimeError('insufficient fresh paired repos')


def main():
    torch.set_num_threads(1)
    codec = Codec()
    fit, _, _, seen = samples(codec)
    pairs = panels(codec, seen.copy())
    sizes = np.array([[size for _,_,size in pair] for pair in pairs])
    print(json.dumps(dict(repos=len(pairs), bytes=sizes.sum(axis=0).tolist())),flush=True)
    for seed in (5605,5606,5607):
        order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(seed)).tolist()
        bits = {}
        for arm in ('natural','mixed'):
            data = [fit[j][0 if arm=='natural' else 1+i%2] for i,j in enumerate(order)]
            model = fit_model(data,seed,1.,vocab=codec.tok.get_vocab_size())
            bits[arm] = np.array([[measure(model,blocks)*ntok for blocks,ntok,_ in pair] for pair in pairs])
            del model
        scores = {arm:(v.sum(axis=0)/sizes.sum(axis=0)).tolist() for arm,v in bits.items()}
        wins = (bits['mixed'] < bits['natural']).sum(axis=0).tolist()
        print(json.dumps(dict(seed=seed, **scores, mixed_repo_wins=wins)),flush=True)


if __name__ == '__main__':
    main()
