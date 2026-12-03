"""Private-import scorer check on a newly trained local smoke output, never an initializer."""
import argparse
import importlib.util
from pathlib import Path
import sys
import torch

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('job', type=Path)
p.add_argument('out', type=Path)
a = p.parse_args()
s = importlib.util.spec_from_file_location('private_score56', a.job/'model.py')
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
assert s.name not in sys.modules and 'train_remat' not in sys.modules
net = m.load(str(a.out), 'cpu')
text = '{"command":"echo λ🧪"}'
ids = net.tokenize(text)
offsets = net.token_offsets(text)
assert net.detokenize(ids) == text and len(offsets) == len(ids)
assert offsets[0][0] == 0 and offsets[-1][1] == len(text)
assert all(0 <= lo <= hi <= len(text) for lo, hi in offsets)
x = torch.tensor([ids if net.bos_id is None else [net.bos_id, *ids]])
with torch.inference_mode():
    y = net.logits(x)
    assert y.shape[:2] == x.shape and y.device.type == 'cpu' and torch.isfinite(y).all()
    x2 = x.clone()
    x2[:, -1] = (x[:, -1] + 1) % y.shape[-1]
    assert x2[0, -1] != x[0, -1]
    y2 = net.logits(x2)
    assert torch.equal(y[:, :-1], y2[:, :-1]) and torch.equal(net.logits(x), y)
assert not {'train', 'train_view', 'train_remat', 'replay'}.intersection(sys.modules)
print('PASS private reload: Unicode roundtrip/offsets, equal prefix after suffix edit, repeat after intervening call', tuple(y.shape))
