import json
from pathlib import Path
import runpy
import sys
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'ink12-narrow-residual-60m/checks'))
from verify_group96 import signature

control, candidate = map(Path, sys.argv[1:3]); seed = int(sys.argv[3])
a, *rest_a = signature(control, 3, 112)
b, *rest_b = signature(candidate, 3, 112)
assert a.pop('rel_extent') == 32 and b.pop('rel_extent') == 64
assert a == b and rest_a == rest_b and a['sliding_window_size'] == 32
ns = runpy.run_path(str(Path(__file__).with_name('train.py')))
states = []
for arm, cls in [(control, ns['native'].M.Inkling2Mini), (candidate, ns['ExtendedLag'])]:
    cfg = json.loads((arm/'config.json').read_text())['model']
    torch.manual_seed(seed); model = cls(cfg); model.init_weights(seed); states.append(model.state_dict())
old, new = states
assert old.keys() == new.keys()
trained = torch.load(candidate/'model.pt', map_location='cpu', weights_only=True)
extra = 0
for k, v in new.items():
    if k.endswith('.rel_proj.weight'):
        assert v.shape == (64, 8) and torch.equal(v[:32], old[k])
        assert not v[32:].count_nonzero()
        if int(k.split('.')[1]) in (5, 11):
            assert trained[k][32:].abs().sum(1).gt(0).all(), k
        else:
            assert not trained[k][32:].count_nonzero(), k
        extra += v[32:].numel()
    else:
        assert torch.equal(v, old[k]), k
assert extra == 3072
print(f'Matched {len(old)} shared tensors or prefixes; {extra} extra zero-init weights, only full layers learned added rows')
