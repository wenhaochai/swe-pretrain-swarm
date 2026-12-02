"""Score the seed-54 pair on new train repositories without selecting on resolution."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics

import numpy as np


def evaluator():
    p = Path(__file__).with_name('ink18-external-pair.py')
    spec = importlib.util.spec_from_file_location('external_pair', p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def panel(m, train, fixture, n):
    blocked = {m.repo(row) for row in m.records(fixture)}
    # Exclude the original panel by its score-independent rule, even if an earlier
    # unresolved session from one of those repos would qualify in the new panel.
    first = set()
    for row in m.records(train):
        key, text = m.repo(row), row['text']
        if not key or key in blocked or key in first or not row.get('resolved') or len(text) > 65000:
            continue
        if m.score.tool_args_spans(text, m.score.tool_call_spans(text, m.score.assistant_spans(text))):
            first.add(key)
            if len(first) == 12:
                break
    assert len(first) == 12
    blocked.update(first)
    for row in m.records(train):
        key, text = m.repo(row), row['text']
        if not key or key in blocked or len(text) > 65000:
            continue
        spans = m.score.tool_args_spans(text, m.score.tool_call_spans(text, m.score.assistant_spans(text)))
        if not spans:
            continue
        blocked.add(key)
        yield text, spans, row.get('resolved')
        n -= 1
        if not n:
            return


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('submission', 'control', 'prior', 'train', 'fixture', 'out'):
        ap.add_argument('--'+key, required=True, type=Path)
    ap.add_argument('--repos', type=int, default=24)
    a = ap.parse_args()
    assert a.repos > 1 and all('train' in p.resolve().parts and 'dev' not in p.resolve().parts for p in (a.train,a.fixture))
    m = evaluator()
    hashes = [hashlib.sha256((p/'custom_tok.json').read_bytes()).hexdigest() for p in (a.control,a.prior)]
    assert hashes[0] == hashes[1]
    models = [m.score.load_model(str(a.submission), str(p), 'cpu').eval() for p in (a.control,a.prior)]
    rows = []
    for text, spans, resolved in panel(m,a.train,a.fixture,a.repos):
        ids = models[0].tokenize(text)
        assert ids == models[1].tokenize(text) and models[0].detokenize(ids) == text
        offsets = m.appl.decode_offsets(models[0], ids, text)
        assert offsets is not None and len(offsets) == len(ids)
        mask = m.score.model_output_mask(text,offsets,spans)
        c,p = m.paired_bits(models, ids, mask, 'cpu')
        if not rows:
            for model, actual in zip(models, (c,p)):
                ref = np.nansum(m.bpb.token_bits(model,ids,'cpu')[mask])
                np.testing.assert_allclose(actual, ref, rtol=1e-7, atol=1e-5)
        rows.append(dict(arg_bytes=m.score.span_bytes(text,spans),control_bits=float(c),prior_bits=float(p),resolved=resolved))
        print('scored repository', len(rows), flush=True)
    assert len(rows) == a.repos
    n = sum(r['arg_bytes'] for r in rows)
    c,p = [sum(r[k+'_bits'] for r in rows) for k in ('control','prior')]
    ds = [(r['prior_bits']-r['control_bits'])/r['arg_bytes'] for r in rows]
    loo = [(p-c-r['prior_bits']+r['control_bits'])/(n-r['arg_bytes']) for r in rows]
    summary = dict(repos=len(rows),arg_bytes=n,control=c/n,prior=p/n,delta=(p-c)/n,wins=sum(d<0 for d in ds),median_repo_delta=statistics.median(ds),leave_one_out_range=[min(loo),max(loo)],tokenizer_sha256=hashes[0])
    with a.out.open('x') as f:
        json.dump(dict(summary=summary,rows=rows),f,indent=2,allow_nan=False)
        f.write('\n')
    print(summary,flush=True)


if __name__ == '__main__':
    main()
