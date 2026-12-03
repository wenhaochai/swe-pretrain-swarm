"""Count real helper entries by core layer during a forward and its backward."""
from collections import Counter
from functools import wraps
import importlib.util
import json
from pathlib import Path
import sys

import torch

spec = importlib.util.spec_from_file_location('m', Path(sys.argv[1]) / 'model.py')
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
torch.set_num_threads(1); torch.manual_seed(55)
model = m.Inkling2Mini(dict(hidden=64, inter=192, heads=4, kv_heads=2, head_dim=16,
                            d_rel=4, rel_extent=32, sliding_window_size=32,
                            loop_num_passes=1, vocab=256, eos_id=255))
model.init_weights(55)
lo, hi = model.c['loop_start'], model.c['loop_end']
visits = Counter()

def count(fn):
    @wraps(fn)
    def wrapped(block, *args):
        visits[phase, fn.__name__, block.layer_idx] += 1
        return fn(block, *args)
    return wrapped

helpers = ['_block_pre', '_block_attn', '_block_post']
for name in helpers:
    setattr(m, name, count(getattr(m, name)))
ids = torch.randint(0, 240, (2, 32)); ids[:, 13] = 255
cu, mx = m.doc_boundaries(ids, 255)
for keep in (0, 3, 6):
    model.c['keep_post_layers'] = keep
    model.zero_grad(set_to_none=True); visits.clear()
    phase = 'forward'
    loss = model.hidden(ids.flatten(), cu, mx).float().square().sum()
    phase = 'backward'; loss.backward()
    for layer in range(lo, hi):
        assert [visits['forward', name, layer] for name in helpers] == [1, 1, 1]
        assert [visits['backward', name, layer] for name in helpers] == [1, 0, int(layer >= lo+keep)]
    print(json.dumps(dict(keep=keep, backward_entries={name:sum(visits['backward', name, i]
                          for i in range(lo, hi)) for name in helpers})))
