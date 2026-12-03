"""Local scorer-context witness only. python3 -I -B scorer_context.py; no dev or CUDA."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch


def load(name, path, sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bpb = load('local_bpb', Path('/task/nanotb/bpb.py'), '59a3976ed22f5df8839bb932986cf31724342754b158f6a76f1bca0679fb6c10')
payload = Path(__file__).resolve().parents[3] / 'sr-50/data-inkref15-preflight/payload'
sb = load('reference_sb', payload/'inkling_split_band.py', '58699fa9531f5b9429e8583f5748b1f8aeb190d6b8f3090a9e3dea57f3b97b18')


class Witness:
    bos_id, context = None, 32768

    def logits(self, ids):
        self.entry = dict(grad=torch.is_grad_enabled(), inference=torch.is_inference_mode_enabled())
        def tensor(h): return torch.ones(4, h, 64)
        with torch.enable_grad():
            outputs = sb._far_ref_fwd_bwd_oracle(tensor(16), tensor(4), tensor(4), tensor(16),
                                                  torch.zeros(4,16), tensor(16), torch.tensor([0,4]), .125)
        assert all(x.isfinite().all() for x in outputs)
        return torch.zeros(*ids.shape, 4)


torch.set_num_threads(1)
w = Witness()
assert bpb.token_bits(w, [0,1,2], 'cpu')[1:].tolist() == [2., 2.]
normal = w.entry
assert normal == dict(grad=False, inference=False)
with torch.inference_mode():
    try: bpb.token_bits(w, [0,1,2], 'cpu')
    except RuntimeError as e:
        error = str(e)
        assert 'does not require grad' in error
    else: raise AssertionError('expected backend oracle to require autograd')
assert w.entry == dict(grad=False, inference=True)
print(json.dumps(dict(local_window_entry=normal, outer_inference_entry=w.entry, outer_error=error, cuda_tested=False)))
