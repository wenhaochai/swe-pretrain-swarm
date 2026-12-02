"""Synthetic D1024 sliding block: hold inputs fixed, measure content vs lag logit spread."""
import json
import sys
from pathlib import Path
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import model as M

torch.set_num_threads(1)
# Instantiate just one sliding layer. Use the actual stock init routine with a tiny vocabulary.
cfg = dict(vocab=128, layers=1, hidden=1024, inter=3072, heads=16, kv_heads=4, head_dim=64,
           d_rel=16, rel_extent=1024, sliding_window_size=1024)
m = M.Inkling2Mini(cfg)
m.init_weights(48)
b = m.layers[0]
with torch.no_grad():
    gen = torch.Generator().manual_seed(9381)
    x = F.rms_norm(torch.randn(512, 1024, generator=gen), (1024,))
    ds = torch.zeros(len(x), dtype=torch.int32)
    raw = b.k_proj(x)
    conv = M.static_sconv_triton(raw, b.k_sconv, ds).view(512, 4, 64)
    q = M.scaled_l2_clip(b.q_proj(x).view(512,16,64), b.q_scale.view(16,64), b.qk_clip)
    rel = b.rel_proj(M.scaled_l2_clip(b.rel_linear(x).view(512,16,16), b.rel_scale.view(16,16), b.rel_clip))
    dsamp = torch.arange(32); t = torch.arange(31,512); lag = rel[t,:,:32]; result = {}
    for name, gain in [('stock',1.),('keygain',5**0.5)]:
        pre = conv * gain
        k = M.l2_clip(pre,b.qk_clip).repeat_interleave(4,dim=1)
        dot = torch.einsum('thd,twhd->thw',q[t],k[t[:,None]-dsamp])/8
        # Average within-query variance across valid offsets; offset-invariant logits cannot select a key.
        spread = lambda z: z.var(dim=-1,unbiased=False).mean().sqrt().item()
        result[name] = dict(content_spread=spread(dot),lag_spread=spread(lag),
                            clipped_fraction=(pre.norm(dim=-1)>b.qk_clip).float().mean().item())
    print(json.dumps(result,indent=2))
