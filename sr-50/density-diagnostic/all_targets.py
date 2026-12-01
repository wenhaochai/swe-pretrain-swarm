"""Train-only CPU comparison without selecting short spans; run once per seed."""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--code', type=Path, required=True, help='trusted hybrid recipe source')
    for arm in ('parent', 'density', 'placebo'):
        p.add_argument('--' + arm, type=Path, required=True)
    p.add_argument('--sessions', nargs=2, type=int, default=(640, 672), metavar=('START', 'STOP'))
    p.add_argument('--fresh-repos', type=int, metavar='N', help='select first N distinct nonempty repo keys in range not seen before START')
    args = p.parse_args()
    sys.path.insert(0, str(args.code.resolve()))
    import train as tr
    from nanotb.appl import decode_offsets
    from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

    paths = [args.parent, args.density, args.placebo]
    assert len({(path / 'custom_tok.json').read_bytes() for path in paths}) == 1
    models = [tr.M.load(str(path), torch.device('cpu')) for path in paths]
    data, offsets = tr.load_source_tokens('/data/train')
    first, stop = args.sessions
    if not 192 <= first < stop <= len(offsets):
        p.error('choose held-out sessions after the 192 fitting sessions and within /data/train')
    decoder = tr.SourceDecoder('/data/tokenizer/tokenizer.json')
    bits = np.zeros(3, dtype=np.float64)
    sessions = nbytes = targets = 0
    rows = []
    indices = range(first, stop)
    if args.fresh_repos is not None:
        import gzip
        import json
        if args.fresh_repos < 1:
            p.error('--fresh-repos must be positive')
        indices = []
        seen = set()
        with gzip.open('/data/train/sessions.jsonl.gz', 'rt') as f:
            for i, line in enumerate(f):
                if i >= stop:
                    break
                key = json.loads(line).get('repo_key')
                if not key or key in seen:
                    continue
                seen.add(key)
                if i >= first:
                    indices.append(i)
                    if len(indices) == args.fresh_repos:
                        break
        if len(indices) != args.fresh_repos:
            p.error('not enough distinct fresh repositories in range')
        print('selected by repository before reading masks:', indices, flush=True)
    with torch.inference_mode():
        for i in indices:
            lo, hi = offsets[i]
            text = decoder.decode_body(data, max(lo, hi - 2048), hi)[0]
            a = assistant_spans(text)
            c = tool_call_spans(text, a)
            g = tool_args_spans(text, c)
            if not g:
                continue
            ids = list(models[0].tokenize(text))
            off = decode_offsets(models[0], ids, text)
            assert off is not None
            mask = model_output_mask(text, off, a) & model_output_mask(text, off, c) & model_output_mask(text, off, g)
            assert not mask[0]
            sessions += 1
            size = span_bytes(text, g)
            before = bits.copy()
            nbytes += size
            targets += int(mask.sum())
            for j in range(1, len(ids), 128):
                end = min(j + 128, len(ids))
                ix = np.flatnonzero(mask[j:end]) + j
                if not len(ix):
                    continue
                start = max(0, end - 256)
                x = torch.tensor(ids[start:end]); pos = torch.tensor(ix - start - 1)
                for k, model in enumerate(models):
                    bits[k] += torch.nn.functional.cross_entropy(model.logits(x[None])[0, pos], x[pos + 1], reduction='sum').item() / math.log(2)
            rows.append([size, *(bits - before)])
    assert nbytes and targets
    print(f'{sessions} sessions; {nbytes} argument bytes; {targets} targets; columns: parent, density, placebo')
    print(bits / nbytes)
    rows = np.asarray(rows)
    rng = np.random.default_rng(0)
    totals = rows[rng.integers(len(rows), size=(10000, len(rows)))].sum(axis=1)
    for k, label in ((1, 'parent'), (3, 'placebo')):
        gain = (totals[:, k] - totals[:, 2]) / totals[:, 0]
        print(f'{label} minus density, paired session bootstrap 95%:', np.quantile(gain, [.025, .975]))


if __name__ == '__main__':
    main()
