#!/usr/bin/env python3
"""Verify Unified Area A4 (v3a & v5a) composes cleanly with sr63_cuda_graphs (GraphedTrunkEngine dryrun capture + replay + backward)."""
from __future__ import annotations

import os
import subprocess
import sys

os.environ["TRITON_INTERPRET"] = "1"


def run_check(tree_dir: str, label: str) -> None:
    cg_dir = "/tmp/sr63_cg_check"
    os.makedirs(cg_dir, exist_ok=True)
    cg_src = subprocess.check_output(
        [
            "git",
            "-C",
            "/tmp/forum",
            "show",
            "origin/sr-63/kernel-a11-cudagraphs:sr-63/a11_abc_unified_prod/sr63_cuda_graphs.py",
        ]
    )
    with open(os.path.join(cg_dir, "sr63_cuda_graphs.py"), "wb") as f:
        f.write(cg_src)

    code = f"""
import os, sys
os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, {tree_dir!r})
sys.path.insert(0, {cg_dir!r})

import torch
import model as M
import inkling_sconv
import sr35_static_sconv_kv
import sr63_cuda_graphs as CG

M.configure_kernel_set("gd_joint_opt")
M.G2_EPILOGUE = True
M.G2_KERNEL = True
M.G2_BWD2 = 3
M.G2_BOUNDARY = True
inkling_sconv.PACKED_MIN_N = 16
if hasattr(sr35_static_sconv_kv, "PACKED_MIN_N"):
    sr35_static_sconv_kv.PACKED_MIN_N = 16

cfg = dict(M.CONFIG)
cfg.update(
    vocab=256,
    hidden=128,
    inter=256,
    layers=6,
    heads=4,
    kv_heads=2,
    head_dim=32,
    d_rel=16,
    sliding_window_size=16,
    rel_extent=16,
    n_layers_per_attn_res_block=2,
    loop_num_passes=1,
    loop_start=0,
    loop_end=0,
    checkpoint_loop=False,
    emb_drop=0.0,
)
torch.manual_seed(0)
m_ref = M.Inkling2Mini(cfg)
m_ref.init_weights(42)

m_cg = M.Inkling2Mini(cfg)
m_cg.load_state_dict({{k: v.clone() for k, v in m_ref.state_dict().items()}})

class DummyOpt:
    def __init__(self, mod):
        self.muon_params = [p for p in mod.parameters() if p.ndim >= 2]
        self.adam_params = [p for p in mod.parameters() if p.ndim < 2]
        n_a = sum(p.numel() for p in self.adam_params)
        self.adam_flat_buf = torch.zeros(n_a, dtype=torch.float32)
        self._adam_flat_views = []
        off = 0
        for p in self.adam_params:
            n = p.numel()
            self._adam_flat_views.append(self.adam_flat_buf[off:off+n].view_as(p))
            off += n
        self.use_zero1_adam = False
        self.zero1_adam = None
    def zero_grads(self):
        for p in self.muon_params + self.adam_params:
            p.grad = None

opt_cg = DummyOpt(m_cg)
N = 64
ids = torch.randint(1, 250, (N,), dtype=torch.long)
ids[19] = 0
ids[47] = 0
cu, mx = M.doc_boundaries(ids.view(1, N), 0)

# 1. Reference standard hidden + backward
h_ref = m_ref.hidden(ids, cu_seqlens=cu, max_seqlen=mx)
w_loss = torch.randn_like(h_ref)
loss_ref = (h_ref * w_loss).sum()
loss_ref.backward()

# 2. GraphedTrunkEngine dryrun CPU capture + replay + backward
eng = CG.GraphedTrunkEngine(M, m_cg, opt_cg, N_micro=N, eos_id=0)
eng.capture(ids, sample_cu=(cu, mx), warmup_iters=2, _dryrun_cpu_capture=True)
opt_cg.zero_grads()
h_cg = eng.run_hidden(ids, cu, max_seqlen=mx)
loss_cg = (h_cg * w_loss).sum()
loss_cg.backward()

max_h_diff = float((h_ref.detach() - h_cg.detach()).abs().max().item())
max_g_diff = 0.0
for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
    g1 = p1.grad.float() if p1.grad is not None else torch.zeros_like(p1, dtype=torch.float32)
    g2 = p2.grad.float() if p2.grad is not None else torch.zeros_like(p2, dtype=torch.float32)
    gd = float((g1 - g2).abs().max().item())
    if gd > max_g_diff:
        max_g_diff = gd

print(f"[{{ {label!r} }}] PASS: |dh|={{max_h_diff:.3e}} |dLoss|={{abs(float(loss_ref - loss_cg)):.3e}} max_|dGrad|={{max_g_diff:.3e}}")
assert max_h_diff < 1e-5, max_h_diff
assert max_g_diff < 1e-4, max_g_diff
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


if __name__ == "__main__":
    run_check("/tmp/forum/sr-24/a4-joint-v2-merge", "Wave1_v3a + A11_CUDAGraphs")
    run_check("/workspace/a4_joint_v5_merge", "Wave2_v5a + A11_CUDAGraphs")
    run_check("/workspace/a4_joint_v6_merge", "Wave2.1_v6a + A11_CUDAGraphs")
