"""Hold optimizer, fitting repos and update count fixed; vary interior sampling.
Score all bytes of each eligible held-out call, not just its opening. Train only.
"""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).parent))
from check_train_args import assistant_spans, tool_call_spans, tool_args_spans
from probe_loss_weight import fit_model, measure


def chunk(prefix, arg, offset, size=64):
    target = arg[offset:offset+size]
    history = (prefix + arg[:offset])[-(128-len(target)):]
    assert len(history) and len(target)
    return torch.tensor(list(history+target)), len(history)


def sample():
    pairs, scored = [], []
    seen = set()
    call_lengths = []
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            row = json.loads(line); repo = row.get('repo_key') or row.get('repo')
            if not repo or repo in seen:
                continue
            h = hashlib.sha256(repo.encode()).digest()
            test = h[0] % 4 == 0
            if test and len(call_lengths) == 24 or not test and len(pairs) == 32:
                continue
            text = row['text']
            for a,b in tool_args_spans(text, tool_call_spans(text, assistant_spans(text))):
                arg = text[a:b].encode(); prefix = text[max(0,a-128):a].encode()[-128:]
                if not 256 <= len(arg) <= 768 or len(prefix)<64:
                    continue
                if test:
                    rows = [chunk(prefix,arg,i) for i in range(0,len(arg),64)]
                    assert sum(len(x)-s for x,s in rows) == len(arg)
                    scored.extend(rows); call_lengths.append(len(arg))
                else:
                    i = 128+int.from_bytes(h[1:9],'big') % (len(arg)-191)
                    pairs.append((chunk(prefix,arg,0),chunk(prefix,arg,i)))
                seen.add(repo)
                break
            if len(call_lengths)==24 and len(pairs)==32:
                return pairs, scored, sum(call_lengths)
    raise RuntimeError('insufficient repository-disjoint calls')


def main():
    torch.set_num_threads(1); pairs, probe, nbytes = sample()
    print(json.dumps(dict(fit_repos=len(pairs), probe_repos=24, probe_bytes=nbytes)),flush=True)
    for seed in (5605,5606,5607):
        order = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed)).tolist()
        scores = {}
        for arm in ('opening','mixed','interior'):
            data = [pairs[j][int(arm=='interior' or arm=='mixed' and i%2==1)] for i,j in enumerate(order)]
            model = fit_model(data,seed,1.)
            scores[arm] = measure(model,probe)
        print(json.dumps(dict(seed=seed, **scores)),flush=True)


if __name__ == '__main__':
    main()
