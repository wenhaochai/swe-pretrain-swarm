"""Choose one logit scale per fit on train repos; test only the frozen choice on other train repos."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, '/task')
from nanotb.score import assistant_spans, load_model, model_output_mask, tool_args_spans, tool_call_spans

GRID = (0.5, 0.7, 0.85, 1., 1.15, 1.3, 1.5, 1.75, 2.)


def panel(tokenizer, excluded, fold):
    seen = set(excluded)
    with gzip.open('/data/train/sessions.jsonl.gz', 'rt') as f:
        for line in f:
            row = json.loads(line)
            key, text = row['repo_key'], row['text']
            if row['resolved'] != 1 or not key or key in seen:
                continue
            if hashlib.sha256(('sr45-temperature-v1:' + key).encode()).digest()[0] % 2 != fold:
                continue
            spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
            if len(spans) < 3:
                continue
            u, v = spans[len(spans) // 2]
            size = len(text[u:v].encode())
            if not 8 <= size <= 2048:
                continue
            offsets = np.asarray(tokenizer.token_offsets(text))
            target = np.flatnonzero(model_output_mask(text, offsets, [(u, v)]))
            if not len(target) or target[0] < 1:
                continue
            seen.add(key)
            yield key, row['id'], (u,v), size, tokenizer.tokenize(text), target


@torch.inference_mode()
def evaluate(models, excluded, fold, scales):
    digest = hashlib.sha256()
    keys, sizes, losses = set(), [], []
    for key, sid, span, size, ids, targets in panel(models[0], excluded, fold):
        b = np.zeros((len(models), len(scales[0])))
        while len(targets):
            group = targets[targets < targets[0]+64]; targets = targets[len(group):]
            end = int(group[-1]); start = max(0, end-256)
            x = torch.tensor([ids[start:end]]); pos = torch.tensor(group-start-1)
            y = torch.tensor([ids[int(i)] for i in group]); assert pos.min() >= 0
            for k, model in enumerate(models):
                logits = model.logits(x)[0,pos].float()
                for j, s in enumerate(scales[k]):
                    b[k,j] += F.cross_entropy(logits*s, y, reduction='sum').item()/math.log(2)
        digest.update(json.dumps([key,sid,span]).encode()+b'\n')
        keys.add(key); sizes.append(size); losses.append(b)
        if len(keys) == 32:
            break
    assert len(keys) == 32
    return keys, np.asarray(sizes), np.asarray(losses), digest.hexdigest()


def contrast(delta, sizes):
    rng = np.random.default_rng(45)
    ix = rng.integers(0, len(sizes), (10000,len(sizes)))
    return dict(delta_bpb=delta.sum()/sizes.sum(), repo_wins=int((delta<0).sum()),
                paired_repo_bootstrap_95=np.quantile(delta[ix].sum(1)/sizes[ix].sum(1), [.025,.975]).tolist())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('code','fixture','aligned','independent','out'):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    assert (a.aligned/'custom_tok.json').read_bytes() == (a.independent/'custom_tok.json').read_bytes()
    models = [load_model(str(a.code),str(d),'cpu').eval() for d in (a.aligned,a.independent)]
    with gzip.open(a.fixture/'train/sessions.jsonl.gz','rt') as f:
        excluded = {json.loads(line)['repo_key'] for line in f}
    fit, sizes, b, h = evaluate(models, excluded, 0, [GRID,GRID])
    fit_bpb = b.sum(0)/sizes.sum()
    best = [GRID[int(i)] for i in fit_bpb.argmin(1)]
    out = dict(arms=['aligned','independent'], grid=GRID, fit_repos=len(fit), fit_bytes=int(sizes.sum()),
               fit_hash=h, fit_bpb=fit_bpb.tolist(), selected=best)
    print('Selected on fit repos:',best,flush=True)
    test, sizes, b, h = evaluate(models, excluded, 1, [[1.,s] for s in best])
    assert not fit.intersection(test)
    out.update(test_repos=len(test), test_bytes=int(sizes.sum()), test_hash=h,
               test_bpb_native_selected=(b.sum(0)/sizes.sum()).tolist(),
               calibration_changes=[contrast(bits[:,1]-bits[:,0],sizes) for bits in b.transpose(1,0,2)],
               independent_minus_aligned=[contrast(b[:,1,j]-b[:,0,j],sizes) for j in (0,1)])
    a.out.write_text(json.dumps(out,indent=2)+'\n'); print(json.dumps(out),flush=True)
