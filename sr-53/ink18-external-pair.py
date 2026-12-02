"""Paired read-only train-repository evaluation; writes aggregates, never text or IDs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.append('/task')
from nanotb import appl, bpb, score


def records(path):
    with gzip.open(path, 'rt') as src:
        for line in src:
            yield json.loads(line)


def repo(row):
    return row.get('repo_key') or row.get('repo')


def selected(train, fit, count):
    blocked = {repo(row) for row in records(fit)}
    # Select short, complete sessions independently of scores (CPU screen).
    seen = set()
    for row in records(train):
        key, text = repo(row), row['text']
        if not key or key in blocked or key in seen or not row.get('resolved') or len(text) > 65000:
            continue
        spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        if not spans:
            continue
        seen.add(key)
        yield text, spans
        if len(seen) == count:
            break


@torch.no_grad()
def paired_bits(models, ids, mask, device):
    a, b = models
    assert a.context == b.context and a.bos_id == b.bos_id
    totals = np.zeros(2)
    t = torch.tensor(ids, dtype=torch.long, device=device)
    for lo, hi, start, prepend in bpb.plan(len(ids), bpb.window_len(a), a.bos_id, ids[0]):
        first = max(start, lo + 1 - int(prepend))
        scored = np.flatnonzero(mask[first:hi]) + first
        if not len(scored):
            continue
        x = t[lo:hi]
        if prepend:
            x = torch.cat([t.new_tensor([a.bos_id]), x])
        pos = torch.as_tensor(scored-lo+int(prepend)-1, device=device)
        for k, model in enumerate(models):
            lg = model.logits(x[None])[0].index_select(0, pos)
            totals[k] += bpb._bits_of(lg, t[scored]).sum()
    return totals


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('submission','control','prior','train','fit','out'):
        ap.add_argument('--'+key, type=Path, required=True)
    ap.add_argument('--repos', type=int, default=12)
    args = ap.parse_args()
    for path in (args.fit,args.train):
        if 'dev' in path.resolve().parts:
            raise ValueError('train-only evaluation')
    hashes = [hashlib.sha256((p/'custom_tok.json').read_bytes()).hexdigest() for p in (args.control,args.prior)]
    assert hashes[0] == hashes[1]
    models = [score.load_model(str(args.submission), str(p), 'cpu').eval() for p in (args.control,args.prior)]
    rows = []
    for text, spans in selected(args.train,args.fit,args.repos):
        ids = models[0].tokenize(text)
        assert ids == models[1].tokenize(text) and models[0].detokenize(ids) == text
        offsets = appl.decode_offsets(models[0], ids, text)
        assert offsets is not None and len(offsets)==len(ids)
        mask = score.model_output_mask(text,offsets,spans)
        bits = paired_bits(models, ids, mask, 'cpu')
        if not rows:
            for i,m in enumerate(models):
                reference = np.nansum(bpb.token_bits(m,ids,'cpu')[mask])
                np.testing.assert_allclose(bits[i],reference,rtol=1e-7,atol=1e-5)
        rows.append(dict(arg_bytes=score.span_bytes(text,spans),control_bits=float(bits[0]),prior_bits=float(bits[1])))
        print('scored repo',len(rows),flush=True)
    assert len(rows)==args.repos
    n=sum(r['arg_bytes'] for r in rows)
    c,p=[sum(r[k+'_bits'] for r in rows)/n for k in ('control','prior')]
    summary=dict(repos=len(rows),arg_bytes=n,control=c,prior=p,delta=p-c,wins=sum(r['prior_bits']<r['control_bits'] for r in rows),tokenizer_sha256=hashes[0])
    args.out.write_text(json.dumps(dict(summary=summary,rows=rows),indent=2)+'\n')
    print(summary,flush=True)

if __name__=='__main__':
    main()
