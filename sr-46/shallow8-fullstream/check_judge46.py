"""Exercise the live judge probes using a TRAIN session (CPU, reduced model)."""
import json
import sys
from pathlib import Path

import torch

sys.path.append('/task')
from nanotb import bpb, score

torch.set_num_threads(1)
code, ckpt, fixture = sys.argv[1:]
dev = torch.device('cpu')
m = score.load_model(code, ckpt, dev)
s = json.loads(Path(fixture).read_text())['text']
ids = m.tokenize(s)
assert m.detokenize(ids) == s
from nanotb.appl import decode_offsets

off = decode_offsets(m, ids, s)
assert off is not None and len(off) == len(ids)
probe = bpb.stateless_probe_init(m, ids, dev, seed=46)
assert probe is not None
causal = bpb.causal_check(m, ids, dev, seed=46)
stateless = bpb.stateless_probe_check(m, probe, dev)
assert causal['ok'] and causal['checks'] and stateless['ok']
print(json.dumps({'roundtrip': True, 'offsets': True, 'causal_max_diff': causal['max_diff'],
                  'stateless_max_diff': stateless['max_diff'], 'stateless_T': stateless['T']}))
