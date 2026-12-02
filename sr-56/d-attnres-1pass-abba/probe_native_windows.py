"""Matched natural vs argument-directed token windows, train only. Saves no fit or data."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).parent))
from check_train_args import assistant_spans, tool_args_spans, tool_call_spans, measure
from probe_loss_weight import fit_model
from nanotb.appl import decode_offsets
from nanotb.score import model_output_mask, span_bytes


class Codec:
    def __init__(self):
        self.tok = Tokenizer.from_file('/data/tokenizer/tokenizer.json')

    def detokenize(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)


def samples(codec, width=64, natural_probe=None, byte_range=(256,768), natural_masks=None, exclude=frozenset()):
    assert width >= 2 and width % 2 == 0
    half = width // 2
    fit, probe, seen = [], [], set()
    nbytes = 0
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt') as f:
        for line in f:
            row = json.loads(line)
            repo = row.get('repo_key') or row.get('repo')
            if not repo or repo in seen or repo in exclude:
                continue
            h = hashlib.sha256(repo.encode()).digest()
            test = h[0] % 4 == 0
            if (test and len(seen)-len(fit) == 16) or (not test and len(fit) == 24):
                continue
            text = row['text']
            args = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
            spans = [s for s in args if byte_range[0] <= span_bytes(text, [s]) <= byte_range[1]]
            if not spans:
                continue
            ids = codec.tok.encode(text, add_special_tokens=False).ids
            offsets = decode_offsets(codec, ids, text)
            assert offsets is not None
            for span in spans:
                idx = np.flatnonzero(model_output_mask(text, offsets, [span]))
                if len(idx) < width+half or idx[0] < half:
                    continue
                lo, end = int(idx[0]), int(idx[-1])+1
                assert end-lo == len(idx)
                natural = int.from_bytes(h[9:17], 'big') % (len(ids)-width+1)
                if test:
                    if natural_probe is not None:
                        natural_probe.append((torch.tensor(ids[natural:natural+width]), half))
                    for i in range(lo, end, half):
                        probe.append((torch.tensor(ids[i-half:min(i+half,end)]), half))
                    nbytes += span_bytes(text, [span])
                else:
                    if natural_masks is not None:
                        natural_masks.append(torch.from_numpy(model_output_mask(text, offsets[natural+1:natural+width], args)))
                    interior = lo + int.from_bytes(h[1:9], 'big') % (end-lo-width+1)
                    fit.append([ (torch.tensor(ids[i:i+width]), half) for i in (natural,lo-half,interior)])
                seen.add(repo)
                break
            if len(seen) == 40:
                return fit, probe, nbytes, seen
    raise RuntimeError('insufficient complete calls')


def main():
    torch.set_num_threads(1)
    codec = Codec()
    fit, probe, size, _ = samples(codec)
    ntok = sum(len(ids)-s for ids,s in probe)
    print(json.dumps(dict(fit_repos=len(fit), probe_repos=16, tokens=ntok, bytes=size)), flush=True)
    for seed in (5605,5606,5607):
        order = torch.randperm(len(fit), generator=torch.Generator().manual_seed(seed)).tolist()
        scores = {}
        for arm in ('natural','mixed'):
            data = [fit[j][0 if arm=='natural' else 1+i%2] for i,j in enumerate(order)]
            model = fit_model(data, seed, 1., vocab=codec.tok.get_vocab_size())
            scores[arm] = measure(model, probe) * ntok / size
            del model
        assert all(math.isfinite(v) for v in scores.values())
        print(json.dumps(dict(seed=seed, **scores)), flush=True)


if __name__ == '__main__':
    main()
