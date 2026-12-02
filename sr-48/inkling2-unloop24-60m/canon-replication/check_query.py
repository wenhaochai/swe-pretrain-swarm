"""Optional CPU unit check: zero init and causal/document masking in the actual full-Q helper."""
import os
import sys
from pathlib import Path
assert len(os.sched_getaffinity(0)) == 1
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path.insert(0, str(Path(__file__).resolve().parent / 'source'))
import model as M
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.manual_seed(57)
b = M.Block(dict(M.CONFIG, hidden=96, inter=288, heads=4, kv_heads=1,
                 head_dim=24, rel_extent=32, sliding_window_size=32), 5)
x = torch.randn(13, 96)
w = torch.randn(4, 1, 96) * .1

@torch.no_grad()
def query(x, ds, weight):
    return M._full_attn_pre(x, x, x, b.q_proj.weight, b.q_scale,
        b.k_proj.weight, b.k_sconv_static, b.k_sconv_proj.weight,
        b.v_proj.weight, b.v_sconv_static, b.v_sconv_proj.weight,
        b.sink_proj.weight, b.rel_linear.weight, b.rel_scale,
        torch.ones(len(x)), ds, 4, 1, 24, 16, b.qk_clip, b.rel_clip, b.eps, weight)[0]

ds = torch.tensor([0]*6 + [6]*7)
assert torch.equal(query(x, ds, None), query(x, ds, torch.zeros_like(w)))
whole = query(x, ds, w)
changed = x.clone()
changed[:6] *= -3
changed[10:] += 20
assert torch.equal(whole[6:10], query(changed, ds, w)[6:10])
print('PASS: identity initialization, cross-document isolation, future isolation')
