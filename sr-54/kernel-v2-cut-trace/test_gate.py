"""CPU harness tests; no claim about the CUDA short-convolution kernel."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from trace import M, torch
from gate import check

ref = M._mlp_normed_and_sconv
assert all(v == 0 for v in check(ref, ref, 'cpu').values())

def missing_scale(*args):
    return ref(*args[:-1], args[-1].detach())

def corrupt_inference(*args):
    y = ref(*args)
    return y * 2 if torch.is_inference(args[0]) else y

for fn, label in ((missing_scale, "'scale': inf"), (corrupt_inference, "'inference': 1.0")):
    try:
        check(ref, fn, 'cpu')
    except ValueError as exc:
        assert label in str(exc), exc
    else:
        raise AssertionError(f'{fn.__name__} passed')
print('CPU gate passed identity and rejected detached scale and corrupted inference.')
