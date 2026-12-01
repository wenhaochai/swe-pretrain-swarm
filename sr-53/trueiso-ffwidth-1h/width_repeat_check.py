"""Train-only post-hoc decomposition. Pass CODE NARROW WIDE HELD_TRAIN_JSONL_GZ."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.append('/task')
from nanotb.bpb import _bits_of, plan, window_len
from nanotb.score import assistant_spans, load_model, model_output_mask, span_bytes, tool_args_spans, tool_call_spans


def groups(tokens):
    # 0: absent token, 1: seen token, 2: trigram seen with no overlap.
    seen, triples = set(), set()
    g = np.zeros(len(tokens), dtype=np.int8)
    for i, t in enumerate(tokens):
        if i >= 5:
            triples.add(tuple(tokens[i-5:i-2]))
        g[i] = 2 if i >= 5 and tuple(tokens[i-2:i+1]) in triples else int(t in seen)
        seen.add(t)
    return g


def main(code, narrow, wide, source):
    assert groups([1, 2, 1, 2, 1, 2, 1]).tolist() == [0, 0, 1, 1, 1, 1, 2]
    assert (Path(narrow)/'custom_tok.json').read_bytes() == (Path(wide)/'custom_tok.json').read_bytes()
    models = [load_model(code, p, 'cpu') for p in (narrow, wide)]
    rows, byte_counts = [], []
    with gzip.open(source, 'rt') as f, torch.inference_mode():
        for line in f:
            text = json.loads(line)['text']
            spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
            ids = list(models[0].tokenize(text)); mask = model_output_mask(text, np.asarray(models[0].token_offsets(text)), spans)
            targets = np.flatnonzero(mask); targets = targets[targets > 0]; row = np.zeros((3, 3))
            for lo, hi, s, prepend in plan(len(ids), window_len(models[0]), models[0].bos_id, ids[0]):
                q = targets[(targets >= s) & (targets < hi)] - lo
                if not len(q): continue
                seg = ids[lo:hi]; g = groups(seg)[q]; row[:, 0] += np.bincount(g, minlength=3)
                x = torch.tensor(([models[0].bos_id] if prepend else []) + seg); pos = q + int(prepend) - 1
                for i, model in enumerate(models):
                    bits = _bits_of(model.logits(x[None])[0][pos], x[pos+1]); row[:, i+1] += np.bincount(g, weights=bits, minlength=3)
            assert row[:, 0].sum() == len(targets)
            rows.append(row); byte_counts.append(span_bytes(text, spans))
    total = np.sum(rows, axis=0); denom = sum(byte_counts)
    print('sessions', len(rows), 'argument bytes', denom, flush=True)
    for name, (n, a, b) in zip(('absent', 'seen', 'trigram', 'pooled'), [*total, total.sum(axis=0)]):
        print(name, 'targets', int(n), 'bits_narrow_wide', a, b, 'contribution_per_total_byte', (b-a)/denom, flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
