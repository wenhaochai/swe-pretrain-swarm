"""Compare saved static scorers on train-only fixture text from replay.py."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.append('/task')
from nanotb.bpb import causal_check, stateless_probe_init, stateless_probe_check, token_bits
from nanotb.score import load_model

here=Path(__file__).resolve().parent
root=Path(sys.argv[1]).resolve()
torch.set_num_threads(1)
models=[load_model(str(recipe),str(root/out),'cpu') for recipe,out in
        [(here.parents[1]/'sr-53/macro-static-trunk/recipe','parent'),(here/'recipe','static')]]
counts=[]; probes=[]
with gzip.open(root/'fixture/train/sessions.jsonl.gz','rt') as f:
    for i in range(3):
        text=json.loads(next(f))['text']
        a,b=models; ids=a.tokenize(text); assert ids==b.tokenize(text) and a.detokenize(ids)==text==b.detokenize(ids)
        np.testing.assert_array_equal(a.token_offsets(text),b.token_offsets(text))
        ids=ids[:289]; assert len(ids)==289
        if i==0: probes=[stateless_probe_init(m,ids,'cpu',max_window=128) for m in models]
        bits=[np.asarray(token_bits(m,ids,'cpu',max_window=128)) for m in models]
        assert bits[0].shape==bits[1].shape==(289,) and bits[0].dtype==bits[1].dtype
        assert bits[0].tobytes()==bits[1].tobytes() and np.isfinite(bits[0][1:]).all()
        counts.append(len(ids))
checks=[causal_check(m,ids,'cpu',max_window=128) for m in models]
stateless=[stateless_probe_check(m,p,'cpu') for m,p in zip(models,probes)]
assert all(r['ok'] and r['checks'] for r in checks) and all(r['ok'] and not r['skipped'] for r in stateless)
print(json.dumps(dict(train_prefix_tokens=counts,window=128,causal_max_diff=[r['max_diff'] for r in checks],
                      stateless_max_diff=[r['max_diff'] for r in stateless])),flush=True)
