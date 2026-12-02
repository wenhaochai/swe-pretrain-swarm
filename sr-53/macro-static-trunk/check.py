"""Compare two actual checkpoints and their scoring calls on train only."""
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
sys.path.append('/task')
from nanotb.bpb import token_bits, causal_check, stateless_probe_init, stateless_probe_check
from nanotb.score import load_model

import tarfile
import tempfile

parent, candidate, out_a, out_b, archive = map(Path,sys.argv[1:])
sources = Path(__file__).resolve().parent / 'recipe'
expected = sorted(p.name for p in sources.glob('*.py'))
with tarfile.open(archive) as packed:
    members = packed.getmembers()
    assert len(expected) == 6 and sorted(m.name for m in members) == expected
    for m in members:
        assert m.isreg() and packed.extractfile(m).read() == (sources/m.name).read_bytes() == (candidate/m.name).read_bytes()
torch.set_num_threads(1)
a,b=[torch.load(p/'model.pt',weights_only=True,map_location='cpu') for p in (out_a,out_b)]
assert a.keys()==b.keys() and all(torch.equal(a[k],b[k]) for k in a)
assert (out_a/'custom_tok.json').read_bytes()==(out_b/'custom_tok.json').read_bytes()
x,y=[json.loads((p/'config.json').read_text()) for p in (out_a,out_b)]
assert x['model']==y['model'];u,v=[s['train_summary'] for s in (x,y)]
for key in ('steps','total_tokens','probe_counts','conj_stats'):
    assert u[key]==v[key]
assert u['steps']==6 and [s['steps'] for s in u['stages']]==[s['steps'] for s in v['stages']]==[2,3,1]
for key in u['ema'].keys()-{'eval_s'}: assert u['ema'][key]==v['ema'][key]
assert 'pointer' not in v and 'dyn_eval' not in y and not (out_b/'head_fisher.pt').exists() and not (out_b/'pointer.pt').exists()
ma,mb=[load_model(str(c),str(p),'cpu') for c,p in ((parent,out_a),(candidate,out_b))];assert not hasattr(mb,'pointer')
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f: texts=[json.loads(next(f))['text'] for _ in range(3)]
counts=[]
for text in texts:
    ids=ma.tokenize(text);assert ids==mb.tokenize(text) and ma.detokenize(ids)==text==mb.detokenize(ids);np.testing.assert_array_equal(ma.token_offsets(text),mb.token_offsets(text))
    mid=text.index('<tool_call>') if '<tool_call>' in text else 0
    start=max(0,len(ma.tokenize(text[:mid]))-16); ids=ids[start:start+289];assert len(ids)>128
    bits=[token_bits(m,ids,'cpu',max_window=128) for m in (ma,mb)];np.testing.assert_array_equal(*bits);assert np.isnan(bits[0][0]) and np.isfinite(bits[0][1:]).all();counts.append(len(ids))
probe=stateless_probe_init(mb,ids,'cpu',max_window=128);mb.logits(torch.tensor(ids[-17:])[None]);assert stateless_probe_check(mb,probe,'cpu')['ok'] and causal_check(mb,ids,'cpu',max_window=128)['ok']
# A static scorer must ignore stale auxiliary files even if they are present.
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for name in ('model.pt', 'custom_tok.json', 'config.json'):
        (root/name).symlink_to((out_b/name).resolve())
    for name in ('pointer.pt', 'head_fisher.pt'):
        (root/name).write_bytes(b'not a checkpoint')
    stale = load_model(str(candidate), str(root), 'cpu')
    with torch.no_grad():
        inp = torch.tensor(ids[:64])[None]
        assert torch.equal(mb.logits(inp), stale.logits(inp))
print(json.dumps(dict(steps=v['steps'],tokens=v['total_tokens'],weights=len(a),matched_score_lengths=counts,ema=v['ema'],causal=True,stateless=True)),flush=True)
