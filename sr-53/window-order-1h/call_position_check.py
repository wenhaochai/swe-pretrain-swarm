"""Paired train-only crop diagnostic: estimate first and later argument bits separately."""
import gzip, itertools, json, sys
import numpy as np
import torch
sys.path.append('/task')
from nanotb.score import assistant_spans, tool_args_spans, tool_call_spans, model_output_mask, span_bytes, load_model
from nanotb.bpb import _bits_of, plan, window_len

code, adjacent, alternate, source, start, stop, *options = sys.argv[1:]
assert options in ([], ['all']), 'pass all to score every eligible token'
models = [load_model(code, ck, 'cpu') for ck in (adjacent, alternate)]
rng = np.random.default_rng(5302)
rows = []; repos = []
with gzip.open(source, 'rt') as f, torch.inference_mode():
    for line in itertools.islice(f, int(start), int(stop)):
        item = json.loads(line); text = item['text']
        spans = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        if not spans: continue
        ids = models[0].tokenize(text); off = np.asarray(models[0].token_offsets(text))
        groups = (spans[:1], spans[1:]); row = np.zeros((2, 4)); samples = []
        for k, group in enumerate(groups):
            ix = np.flatnonzero(model_output_mask(text, off, group)); ix = ix[ix > 0]
            q = ix if options else rng.choice(ix, min(24, len(ix)), replace=False); samples.append(q)
            row[k, :2] = (span_bytes(text, group), len(ix))
        scored = np.zeros(2, dtype=int)
        for lo, hi, s, prepend in plan(len(ids), window_len(models[0]), models[0].bos_id, ids[0]):
            takes = [q[(q >= s) & (q < hi)] for q in samples]; counts = [len(t) for t in takes]; scored += counts
            if not sum(counts): continue
            x = torch.tensor(([models[0].bos_id] if prepend else []) + list(ids[lo:hi])); pos = np.concatenate(takes)-lo+int(prepend)-1
            for m, model in enumerate(models):
                b = np.asarray(_bits_of(model.logits(x[None])[0][pos], x[pos+1]))
                for k, v in enumerate(np.split(b, [counts[0]])):
                    if len(v): row[k, m+2] += v.sum()*row[k, 1]/len(samples[k])
        assert list(scored) == [len(q) for q in samples]; rows.append(row); repos.append(item['repo_key'])
a = np.stack(rows); rng = np.random.default_rng(100); boot = a[rng.integers(len(a), size=(2000, len(a)))].sum(axis=1)
for name, v, z in [('first',a.sum(axis=0)[0],boot[:,0]),('later',a.sum(axis=0)[1],boot[:,1]),('pooled',a.sum(axis=(0,1)),boot.sum(axis=1))]:
    print(name, 'sessions',len(a),'bytes',int(v[0]),'adjacent/alternate',v[2:]/v[0],'delta',(v[3]-v[2])/v[0],'paired95',np.quantile((z[:,3]-z[:,2])/z[:,0],[.025,.975]),flush=True)
# Optional audit when the pair trained on exactly the first N source sessions.
import os
if 'FIT_PREFIX_SESSIONS' in os.environ:
    nfit = int(os.environ['FIT_PREFIX_SESSIONS']); assert 0 < nfit <= int(start)
    with gzip.open(source, 'rt') as f:
        fit = {json.loads(s)['repo_key'] for s in itertools.islice(f,nfit)}
    for label, overlap in [('seen', True), ('unseen', False)]:
        keys = sorted({r for r in repos if (r in fit) == overlap}); assert keys
        grouped = np.stack([a[np.asarray(repos)==r].sum(axis=(0,1)) for r in keys]); v = grouped.sum(axis=0)
        z = grouped[rng.integers(len(keys),size=(2000,len(keys)))].sum(axis=1)
        print(label,'repos',len(keys),'sessions',sum((r in fit)==overlap for r in repos),'bytes',int(v[0]),'delta',(v[3]-v[2])/v[0],'repo_paired95',np.quantile((z[:,3]-z[:,2])/z[:,0],[.025,.975]),flush=True)
