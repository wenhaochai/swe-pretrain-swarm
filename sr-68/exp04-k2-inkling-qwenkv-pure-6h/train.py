"""sr-68 Group C Flagship Pure-Trunk Cross-Family K=2 Trainer (ZERO copy/pointer/TTT).

Trains two architecturally diverse pure-trunk models inside one 6-hour 8xH100 slot (or either member solo via
`--member A|B|both`) and calibrates exact probability-space mixing `log(w*p_A(z_A/T_A) + (1-w)*p_B(z_B/T_B))`:

  - Member A (`Inkling-2-D1280-VESmear`, 292.9M total / 209.0M phys / 417.9M logical non-embed):
      12L (3+3x6+3 = 24 logical visits), D=1280, I=3072, H=15/KV=5, hd=64, 5:1 SWA-1024:Full-32K,
      Pass-Cached Lexical Value Embeddings, <eos>-isolated Bigram Smear, compile-away SurfaceEmbedding,
      Group D kernels (sr-71 AttnRes, sr-72+sr-59 zero-spill fused Triton attn + Step-0 autotuner,
      sr-55 ordered message AttnRes, sr-54 doc meta, sr-53 chunked head).
  - Member B (`DeepQwen3KVsconv-D1280`, 533.0M total / 449.1M non-embed):
      Unlooped 24L x D=1280, I=3584, H=20/KV=10, hd=64, 3:1 SWA-2048:Full-32K native Hopper FA3,
      RoPE-500K, QK-RMSNorm, <eos>-isolated 4-tap K/V static_sconv, Layer-0 Value Residual (ResFormer),
      identity-init per-head sigmoid attn_gate, CompleteP depth scaling, Bigram Smear, SurfaceEmbedding.

Group B + Verified Literature Stack (DIGEST_01 & DIGEST_02):
  - Annealed Reverse-KL ConfPenalty-CE (Pereyra et al. 2017, arXiv:1701.06548; sr-40 #7672849)
  - Aurora alternating Stiefel/Oblique row-norm balancing on rectangular SwiGLU matrices (Dewulf et al. 2026)
  - FreqBand-WD on embed.weight + cat=0 rare-token floor (zhongyu 2026; sr-28) + IBD-Mask (cat=10)
  - 1-sqrt Straight-to-Zero WSD cooldown (Hagele et al. 2024; Bergsma et al. 2025; Singh et al. 2026)
    with cooldown AdamH/AdamW beta2 ramp 0.95 -> 0.985 (Dremov et al. 2025)
  - Optional annealed training-only <tool_args> t+2 MTP head (zero inference cost)
  - Multi-horizon Frobenius-Sphere SWA + BEMA lag-corrected extrapolation (Block & Zhang 2025)
  - Window-sharded DDP exact 6,069-point (w, T_A, T_B) probability-space calibration on unseen-repo holdout docs.
"""
import argparse
import datetime
import gc
import json
import math
import os
import shutil
import sys
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    torch._dynamo.config.recompile_limit = 64
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (
    os.environ.get("NANOTB_ROOT"),
    os.path.dirname(os.path.dirname(HERE)),
    "/opt/start",
    "/workspace",
):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

try:
    from nanotb import clock as _nanotb_clock
except Exception:
    _nanotb_clock = None

# Top-level import per KNOWN_FAILURES #3 (verified exact 2-arg signatures)
try:
    from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans  # noqa: F401
except Exception:
    assistant_spans = tool_call_spans = tool_args_spans = None

import data_pipeline as DP
import lexical as LEX
import model as M


# -------------------------------------------------------------------------------------- CLI Args
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--member", choices=("A", "B", "both"), default="both")
    ap.add_argument("--time_frac_a", type=float, default=0.52, help="Share of train wall budget for Member A when --member both")
    ap.add_argument("--budget", type=float, default=0.0, help="Explicit wall-clock budget override (s); 0=auto")
    ap.add_argument("--target_budget_s", type=float, default=21600.0, help="Default total budget target (s)")
    ap.add_argument("--dev_score_reserve_s", type=float, default=620.0, help="Reserve left for nanotb.score after train.py exits")
    ap.add_argument("--calib_reserve_s", type=float, default=220.0, help="Reserve inside train.py for final K=2 calib + save")
    ap.add_argument("--member_swa_reserve_s", type=float, default=160.0, help="Per-member reserve for SWA/BEMA eval + logprob cache")
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))

    # Shared sequence / batch geometry (constant T*B across entire run: zero stage-ramp OOM)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8, help="Global windows per step (1x32K per GPU on 8xH100)")
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--preflight_b", type=int, default=1, help="Run 1-step Member B CUDA peak preflight before Member A")

    # Member A: Inkling-2-D1280-VESmear
    ap.add_argument("--a_hidden", type=int, default=1280)
    ap.add_argument("--a_inter", type=int, default=3072)
    ap.add_argument("--a_layers", type=int, default=12)
    ap.add_argument("--a_loop_start", type=int, default=3)
    ap.add_argument("--a_loop_end", type=int, default=9)
    ap.add_argument("--a_loop_passes", type=int, default=3)
    ap.add_argument("--a_heads", type=int, default=15)
    ap.add_argument("--a_kv_heads", type=int, default=5)
    ap.add_argument("--a_head_dim", type=int, default=64)
    ap.add_argument("--a_d_rel", type=int, default=16)
    ap.add_argument("--a_rel_extent", type=int, default=1024)
    ap.add_argument("--a_window", type=int, default=1024)
    ap.add_argument("--a_loop_gate_rank", type=int, default=32)
    ap.add_argument("--a_use_ve", type=int, default=1)
    ap.add_argument("--a_use_smear", type=int, default=1)
    ap.add_argument("--a_checkpoint_loop", type=int, default=1)
    ap.add_argument("--a_checkpoint_all", type=int, default=0)
    ap.add_argument("--a_muon_lr", type=float, default=0.008)
    ap.add_argument("--a_adam_lr", type=float, default=0.003)

    # Member B: DeepQwen3KVsconv-D1280 (unlooped 24L native Hopper FA3)
    ap.add_argument("--b_hidden", type=int, default=1280)
    ap.add_argument("--b_inter", type=int, default=3584)
    ap.add_argument("--b_layers", type=int, default=24)
    ap.add_argument("--b_heads", type=int, default=20)
    ap.add_argument("--b_kv_heads", type=int, default=10)
    ap.add_argument("--b_head_dim", type=int, default=64)
    ap.add_argument("--b_window", type=int, default=2048)
    ap.add_argument("--b_global_every", type=int, default=4)
    ap.add_argument("--b_rope_theta", type=float, default=500000.0)
    ap.add_argument("--b_sconv_kernel", type=int, default=4)
    ap.add_argument("--b_use_v_res", type=int, default=1)
    ap.add_argument("--b_use_attn_gate", type=int, default=1)
    ap.add_argument("--b_use_smear", type=int, default=1)
    ap.add_argument("--b_checkpoint_all", type=int, default=0, help="0=auto-probe uncheckpointed at Step-0 preflight (auto-enables ckpt if >62GB)")
    ap.add_argument("--b_muon_lr", type=float, default=0.006)
    ap.add_argument("--b_adam_lr", type=float, default=0.0025)

    # Tokenizer + Data pipeline (matches data_pipeline.py contract)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=600.0)
    ap.add_argument("--stratify_shards", type=int, default=8)
    ap.add_argument("--holdout_docs", type=int, default=64)
    ap.add_argument("--train_probe_docs", type=int, default=32)
    ap.add_argument("--one_win_per_sess", type=int, default=0)
    ap.add_argument("--tier_a_frac", type=float, default=0.80)
    ap.add_argument("--repo_alpha", type=float, default=0.55)
    ap.add_argument("--res0_rel", type=float, default=0.35)
    ap.add_argument("--dup_rel", type=float, default=0.30)
    ap.add_argument("--work_match_block", type=int, default=16)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.25)
    ap.add_argument("--damp_sys_after_p1", type=int, default=1)

    # 11-Category Role-Weighted Loss (cat=0 rare-token floor >= 0.25 per zhongyu 2026; cat=10 IBD-Mask = 0.06)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.44)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.25)
    ap.add_argument("--w_ibd", type=float, default=0.06)
    ap.add_argument("--anneal_start", type=float, default=0.72)
    ap.add_argument("--anneal_min", type=float, default=0.40)
    ap.add_argument("--ce_chunk", type=int, default=2048)

    # Group B Anti-Memorization + Optimizer + Schedule
    ap.add_argument("--beta_conf", type=float, default=0.08, help="Reverse-KL ConfPenalty-CE beta (Pereyra 2017; sr-40)")
    ap.add_argument("--conf_copy_safe", type=int, default=1, help="Zero beta_conf on cat==7 verbatim args_copy (sr-57 #6010ff4)")
    ap.add_argument("--conf_decay_start", type=float, default=0.65)
    ap.add_argument("--conf_zero_frac", type=float, default=0.80)
    ap.add_argument("--mtp_weight", type=float, default=0.10, help="Annealed training-only t+2 tool_args MTP loss weight")
    ap.add_argument("--mtp_zero_frac", type=float, default=0.80)
    ap.add_argument("--aurora", type=int, default=1, help="Aurora Stiefel/Oblique row-norm balancing on SwiGLU up/gate")
    ap.add_argument("--embed_wd", type=float, default=0.0, help="FreqBand-WD base rate for frequent embed tokens (0.0 on pure Hyperball per sr-34 #3393412)")
    ap.add_argument("--beta2_start", type=float, default=0.95)
    ap.add_argument("--beta2_end", type=float, default=0.985)
    ap.add_argument("--warmup_frac", type=float, default=0.02)
    ap.add_argument("--decay_start", type=float, default=0.72)
    ap.add_argument("--decay_shape", choices=("1-sqrt", "power15", "linear"), default="1-sqrt")
    ap.add_argument("--min_lr_ratio", type=float, default=0.015)
    ap.add_argument("--emb_drop_max", type=float, default=0.04)
    ap.add_argument("--mlp_drop_max", type=float, default=0.05)
    ap.add_argument("--drop_path_max", type=float, default=0.04)
    ap.add_argument("--drop_zero_frac", type=float, default=0.86)
    ap.add_argument("--surface_emb", type=int, default=1)

    # Multi-Horizon Spherical SWA + BEMA + EDM2 Power-EMA
    ap.add_argument("--swa_start_frac", type=float, default=0.78)
    ap.add_argument("--swa_max_snaps", type=int, default=12)
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


# ------------------------------------------------------- In-Place Role-Weighted ChunkedCE + ConfPenalty-CE
class ChunkedWeightedCE(torch.autograd.Function):
    """Exact weighted cross-entropy + Reverse-KL Confidence Penalty (`Pereyra et al. 2017`, `arXiv:1701.06548`,
    `sr-40 #7672849`) with zero `[N, V]` logit buffer:

        L_i = w_i * ( -log p_{y_i} - beta_conf * H(p_i) )
        dL_i / dz_v = w_i * ( p_v * (1 + beta_conf * ((z_v - lse) + H(p_i))) - 1_{v == y_i} )

    Peak transient memory is 1-2 `[chunk, V]` FP32 tensors (`256-512 MB` at `chunk=2048, V=32768`).
    Writes (or accumulates if `accumulate_gW=True`) FP32 `dL/dW` directly into `gW_out` so DDP all-reduce
    overlaps with trunk backward.
    """

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out, beta_conf=0.0, loss_scale=1.0, accumulate_gW=False):
        N, D = h.shape
        V = W32.shape[0]
        W_h = W32.to(h.dtype)
        inv_n = float(loss_scale) / float(w.sum().clamp(min=1.0).item())
        if isinstance(beta_conf, torch.Tensor):
            has_beta = True
            beta_t = beta_conf.to(device=h.device, dtype=torch.float32)
            beta_scalar = None
        else:
            beta_scalar = float(beta_conf)
            has_beta = beta_scalar > 0.0
            beta_t = None
        gh = torch.empty_like(h)
        gW_acc = torch.zeros((V, D), dtype=torch.float32, device=h.device)
        loss = torch.zeros((), dtype=torch.float32, device=h.device)

        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            hi = h[i:j]
            ti = tgt[i:j]
            wi = w[i:j]
            logits = (hi @ W_h.t()).float()
            lse = torch.logsumexp(logits, dim=-1)
            tl = logits.gather(1, ti.unsqueeze(1)).squeeze(1)
            rows = torch.arange(j - i, device=h.device)

            if has_beta:
                bi = beta_t[i:j] if beta_t is not None else beta_scalar
                # In-place log-probs ell = logits - lse
                logits.sub_(lse.unsqueeze(1))
                p = logits.exp()
                neg_H = (p * logits).sum(dim=-1)  # = -H(p) <= 0
                loss = loss + ((lse - tl + bi * neg_H) * wi).sum()
                # Exact analytical grad: p * (1 + beta_i * (ell + H)) - one_hot
                # Note ell + H = ell - neg_H; when beta_i == 0 this reduces identically to p - one_hot
                bi_col = bi.unsqueeze(1) if isinstance(bi, torch.Tensor) else bi
                logits.sub_(neg_H.unsqueeze(1)).mul_(bi_col).add_(1.0).mul_(p)
                del p
                logits[rows, ti] -= 1.0
                logits.mul_((wi * inv_n).unsqueeze(1))
            else:
                loss = loss + ((lse - tl) * wi).sum()
                logits.sub_(lse.unsqueeze(1)).exp_()
                logits[rows, ti] -= 1.0
                logits.mul_((wi * inv_n).unsqueeze(1))

            g_chunk = logits.to(h.dtype)
            del logits

            gh[i:j] = g_chunk @ W_h
            gW_acc.add_((g_chunk.t() @ hi).float())
            del g_chunk

        if accumulate_gW:
            gW_out.add_(gW_acc.to(gW_out.dtype))
        else:
            gW_out.copy_(gW_acc.to(gW_out.dtype))
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None, None, None, None


class MTPHead(nn.Module):
    """Lightweight training-only t+2 residual projector for <tool_args> Multi-Token Prediction (zero inference cost)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.norm_w = nn.Parameter(torch.ones(hidden))
        self.proj = nn.Linear(hidden, hidden, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = F.rms_norm(h.float(), (h.shape[-1],), self.norm_w.float(), self.eps).to(h.dtype)
        return h + F.linear(x, self.proj.weight.to(h.dtype))


# -------------------------------------------- MuonH (+Aurora) + AdamH (beta2 ramp) + AdamW (FreqBand-WD)
NS_COEFFS = (3.4445, -4.7750, 2.0315)
_ZERO_INIT_GATE_SUBSTRS = ("ve_gates", "v_res_gate", "attn_gate", "smear_proj")


def newton_schulz(G, steps=5, eps=1e-5):
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def aurora_rectangular_ns(G, steps=5, eps=1e-5):
    """Aurora leverage-aware orthogonalization for tall SwiGLU gate/up matrices (`Dewulf et al. 2026`, DIGEST_02 §4.6).

    Input `G` has batched shape `[K, D, I]` (`I > D`, transposed from `[I, D]` so columns correspond to the `I`
    output MLP neurons). Alternating projection between the Stiefel manifold (Newton-Schulz) and the Oblique
    manifold (uniform neuron column norms) eliminates >25% dead SwiGLU neurons on wide 2.4-3x MLPs.
    """
    O = newton_schulz(G, steps=steps, eps=eps)
    # Project columns (MLP neurons) onto uniform L2 norm, then re-orthogonalize briefly + re-balance
    col_n = O.norm(dim=1, keepdim=True).clamp(min=1e-8)
    O = O / col_n
    O = newton_schulz(O, steps=2, eps=eps)
    col_n = O.norm(dim=1, keepdim=True).clamp(min=1e-8)
    O = O / col_n
    return O


def norm_preserving(P, U, lr):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def clip_grads_(grads, max_norm):
    if not grads:
        return torch.zeros(())
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm.clamp(min=1e-12), max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    mu.lerp_(g, 1.0 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1.0 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    W.copy_(norm_preserving(W[None], u[None], lr)[0])


_adamh_c = _adamh


def build_freqband_wd_vec(tok_counts: np.ndarray, base_wd: float, device: torch.device) -> torch.Tensor:
    """Frequency-stratified embedding weight decay (`zhongyu 2026`, `sr-28`):
      - Frequent tokens (`count >= 1000`): 1.00 * base_wd (anti-memorization on scaffold/boilerplate)
      - Mid tokens (`50 <= count < 1000`): 0.50 * base_wd
      - Rare identifier tokens (`count < 50`): 0.10 * base_wd (protects rare identifiers from erasure).
    """
    c = np.asarray(tok_counts, dtype=np.int64)
    mult = np.where(c >= 1000, 1.0, np.where(c >= 50, 0.50, 0.10)).astype(np.float32)
    return torch.from_numpy(mult * float(base_wd)).to(device=device, dtype=torch.float32).unsqueeze(1)


class MuonHAdamW:
    """Unified optimizer for both Member A (`Inkling2Mini`) and Member B (`DeepQwen3KVsconv`):
      - MuonH (Frobenius hypersphere) on non-zero-init 2D layer matrices, with Aurora alternating Stiefel/Oblique
        balancing on rectangular SwiGLU `gate_proj`/`up_proj`.
      - AdamH (Frobenius hypersphere) on `lm_head.weight` with exact cumulative `b2_prod` bias correction for
        smooth cooldown `beta2: 0.95 -> 0.985` ramp (`Dremov et al. 2025`).
      - AdamW with per-row FreqBand-WD on `embed.weight` and wd=0 on 1D/3D/zero-init 2D gate params + optional MTP.
    """

    def __init__(
        self,
        model,
        embed_wd_vec: torch.Tensor | None = None,
        embed_wd: float = 0.04,
        aurora: bool = True,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        extra_adam_params: list | None = None,
    ):
        self.m = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.b1_prod = 1.0
        self.b2_prod = 1.0
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.aurora = bool(aurora)

        self.head = model.lm_head.weight
        self.embed = model.embed.weight
        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        self.t = 0

        self.muon = []
        self.muon_is_aurora = []
        self.other_adam = []

        for name, p in model.named_parameters():
            if p is self.head or p is self.embed:
                continue
            is_layer_2d = name.startswith("layers.") and p.ndim == 2
            is_zero_gate = any(sub in name for sub in _ZERO_INIT_GATE_SUBSTRS)
            if is_layer_2d and (not is_zero_gate) and float(p.data.norm().item()) > 1e-6:
                self.muon.append(p)
                is_swiglu_tall = (
                    self.aurora
                    and (name.endswith(".gate_proj.weight") or name.endswith(".up_proj.weight"))
                    and p.shape[0] > p.shape[1]
                )
                self.muon_is_aurora.append(is_swiglu_tall)
            else:
                self.other_adam.append(p)

        if extra_adam_params:
            self.other_adam.extend(list(extra_adam_params))

        self.buf = [torch.zeros_like(p) for p in self.muon]
        # Group by (sorted_shape, is_aurora) so Aurora tall SwiGLU matrices batch cleanly together
        self.groups = {}
        for i, (p, is_au) in enumerate(zip(self.muon, self.muon_is_aurora)):
            key = (tuple(sorted(p.shape)), bool(is_au))
            self.groups.setdefault(key, []).append(i)

        self.adam_params = [self.embed] + self.other_adam

        n_all = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in (extra_adam_params or []))
        n_assigned = sum(p.numel() for p in self.muon + [self.head] + self.adam_params)
        assert n_assigned == n_all, f"Param mismatch: {n_assigned} != {n_all}"

        if embed_wd_vec is not None:
            self.embed_wd_vec = embed_wd_vec.to(device=self.embed.device, dtype=torch.float32)
        else:
            self.embed_wd_vec = torch.full(
                (self.embed.shape[0], 1), float(embed_wd), device=self.embed.device, dtype=torch.float32
            )
        self.has_embed_wd = bool(float(self.embed_wd_vec.abs().max().item()) > 0.0)

        # Apply FreqBand-WD explicitly on embed.weight; keep weight_decay=0.0 inside fused AdamW
        param_groups = [
            {"params": [self.embed], "weight_decay": 0.0, "lr": 0.0},
            {"params": self.other_adam, "weight_decay": 0.0, "lr": 0.0},
        ]
        self.adam = torch.optim.AdamW(
            param_groups,
            lr=0.0,
            betas=(self.b1, self.b2),
            eps=self.eps,
            fused=self.embed.is_cuda,
        )

    @torch.no_grad()
    def step(self, lr, adam_lr, cur_beta2=None, lr_mult=1.0, wait=lambda group: None):
        self.t += 1
        b2 = float(self.b2 if cur_beta2 is None else cur_beta2)
        self.b1_prod *= self.b1
        self.b2_prod *= b2
        bc1 = max(1e-12, 1.0 - self.b1_prod)
        bc2 = max(1e-12, 1.0 - self.b2_prod)
        stats = {}

        # 1. MuonH (+Aurora on tall SwiGLU up/gate) on 2D block matrices
        wait("muon")
        g = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_grads_(g, self.mgn)
        torch._foreach_mul_(self.buf, self.m)
        torch._foreach_add_(self.buf, g)
        upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))
        for (_, is_au), idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            O = aurora_rectangular_ns(U) if is_au else newton_schulz(U)
            newP = norm_preserving(P, O, lr)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)

        # 2. AdamH on lm_head (Frobenius hypersphere + smooth beta2 ramp)
        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = clip_grads_([gh], self.mgn)
        _adamh_c(
            self.head,
            gh,
            self.h_mu,
            self.h_nu,
            torch.tensor(lr, device=gh.device, dtype=torch.float32),
            self.b1,
            torch.tensor(b2, device=gh.device, dtype=torch.float32),
            torch.tensor(bc1, device=gh.device, dtype=torch.float32),
            torch.tensor(bc2, device=gh.device, dtype=torch.float32),
            self.eps,
        )

        # 3. AdamW on embed (FreqBand-WD tapered in cooldown) + 1D/3D/zero-init gates
        wait("adam")
        adam_grads = [p.grad for p in self.adam_params if p.grad is not None]
        stats["gnorm_adam"] = clip_grads_(adam_grads, self.mgn)
        # Decoupled FreqBand-WD on embed.weight with gentle cooldown taper (skipped when embed_wd == 0.0)
        if self.has_embed_wd:
            wd_taper = 0.5 + 0.5 * float(lr_mult)
            self.embed.mul_(1.0 - float(adam_lr) * wd_taper * self.embed_wd_vec)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
            grp["betas"] = (self.b1, b2)
        self.adam.step()
        return stats


def allreduce_group(params, world):
    """Coalesced async all-reduce for a list of parameters sharing FP32 dtype (safe for looped core)."""
    if world <= 1 or not params:
        return None
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return None
    flat = torch._utils._flatten_dense_tensors(grads)
    work = dist.all_reduce(flat, op=dist.ReduceOp.AVG, async_op=True)
    return (work, flat, grads)


def finish_allreduce(handle):
    if handle is None:
        return
    work, flat, grads = handle
    work.wait()
    unflat = torch._utils._unflatten_dense_tensors(flat, grads)
    torch._foreach_copy_(grads, unflat)


# ------------------------------------ Window-Sharded Evaluation & Exact K=2 Probability Calibration
def build_eval_windows(offs, doc_ids, T: int, max_windows_per_doc: int = 0):
    """Enumerate all evaluation windows across `doc_ids` sorted longest-first for balanced DDP sharding
    (KNOWN_FAILURES #2: prevents NCCL 600s collective timeouts on variable-length 32K sessions)."""
    stride = max(1, T // 2)
    wins = []
    for d in doc_ids:
        d_i = int(d)
        s0, s1 = int(offs[d_i, 0]), int(offs[d_i, 1])
        L_doc = s1 - s0
        if L_doc < 2:
            continue
        win_start = 0
        n_win = 0
        while win_start < L_doc - 1:
            if max_windows_per_doc > 0 and n_win >= max_windows_per_doc:
                break
            n_win += 1
            win_end = min(L_doc, win_start + T)
            W_len = win_end - win_start
            if W_len < 2:
                break
            p0 = 0 if win_start == 0 else max(0, min(W_len - 1, stride) - 1)
            wins.append((d_i, s0 + win_start, s0 + win_end, p0))
            if win_end >= L_doc:
                break
            win_start += stride
    wins.sort(key=lambda w: (-(w[2] - w[1]), w[0], w[1]))
    return wins


@torch.no_grad()
def eval_docs_agentic_bpb(
    model, toks, cats_mmap, offs, doc_ids, tok_byte_lens, T, device, rank, world, eos_id, max_windows_per_doc=0
):
    """Window-sharded DDP exact 32K sliding-window (stride L//2) AgenticBPB on tool_args (cats 6 & 7)."""
    model.eval()
    wins = build_eval_windows(offs, doc_ids, T, max_windows_per_doc=max_windows_per_doc)
    my_wins = wins[rank::world]
    W_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    W = model.lm_head.weight.to(W_dtype)

    nll_args = 0.0
    bytes_args = 0.0
    nll_all = 0.0
    bytes_all = 0.0

    for _d, abs0, abs1, p0 in my_wins:
        seg = np.asarray(toks[abs0:abs1], dtype=np.int64)
        seg_c = np.asarray(cats_mmap[abs0:abs1], dtype=np.uint8)
        ids_t = torch.from_numpy(seg).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
        h = model.hidden(ids_t, cu, mx)
        h_sc = h[:-1][p0:]
        t_sc = ids_t[1:][p0:]
        c_sc = seg_c[p0 + 1:]
        if h_sc.shape[0] > 0:
            nlls = []
            for k in range(0, h_sc.shape[0], 4096):
                lg = (h_sc[k:k + 4096].to(W_dtype) @ W.t()).float()
                nll_k = torch.logsumexp(lg, dim=-1) - lg.gather(1, t_sc[k:k + 4096, None]).squeeze(1)
                nlls.append(nll_k.cpu().numpy())
            nll_np = np.concatenate(nlls, axis=0)
            b_np = tok_byte_lens[seg[p0 + 1:]]
            nll_all += float(nll_np.sum())
            bytes_all += float(b_np.sum())
            arg_m = (c_sc == 6) | (c_sc == 7)
            if arg_m.any():
                nll_args += float(nll_np[arg_m].sum())
                bytes_args += float(b_np[arg_m].sum())

    stats = torch.tensor([nll_args, bytes_args, nll_all, bytes_all], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    na, ba, nl, bl = stats.tolist()
    ln2 = math.log(2.0)
    bpb_args = (na / (max(ba, 1.0) * ln2)) if ba > 0 else float("nan")
    bpb_all = (nl / (max(bl, 1.0) * ln2)) if bl > 0 else float("nan")
    return bpb_args, bpb_all


@torch.no_grad()
def collect_member_args_logprobs(
    model, toks, cats_mmap, offs, doc_ids, tok_byte_lens, T, device, rank, world, eos_id, temp_grid, max_windows_per_doc=0
):
    """Window-sharded single-pass extractor of exact target log-probabilities `log_softmax(z / T)[target]` on
    `tool_args` (cats 6 & 7) across a dense temperature grid `temp_grid`.

    Memory footprint is ~2 MB per rank (`[N_args_rank, n_temps]` float32) and enables exact 6,069-point
    `(w, T_A, T_B)` probability-space ensemble optimization in < 1.5 seconds with ZERO approximation.
    """
    model.eval()
    wins = build_eval_windows(offs, doc_ids, T, max_windows_per_doc=max_windows_per_doc)
    my_wins = wins[rank::world]
    W_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    W = model.lm_head.weight.to(W_dtype)
    inv_temps = [1.0 / float(t) for t in temp_grid]
    nT = len(inv_temps)

    lp_chunks = []
    byte_chunks = []

    for _d, abs0, abs1, p0 in my_wins:
        seg = np.asarray(toks[abs0:abs1], dtype=np.int64)
        seg_c = np.asarray(cats_mmap[abs0:abs1], dtype=np.uint8)
        c_sc = seg_c[p0 + 1:]
        arg_m = (c_sc == 6) | (c_sc == 7)
        if not arg_m.any():
            continue
        ids_t = torch.from_numpy(seg).to(device=device, dtype=torch.long)
        cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
        h = model.hidden(ids_t, cu, mx)
        arg_idx = torch.from_numpy(np.nonzero(arg_m)[0]).to(device=device, dtype=torch.long)
        h_arg = h[:-1][p0:][arg_idx]
        t_arg = ids_t[1:][p0:][arg_idx]
        b_arg = tok_byte_lens[seg[p0 + 1:][arg_m]]
        byte_chunks.append(b_arg)

        n_a = h_arg.shape[0]
        lp_win = np.empty((n_a, nT), dtype=np.float32)
        for k in range(0, n_a, 2048):
            k2 = min(n_a, k + 2048)
            z = (h_arg[k:k2].to(W_dtype) @ W.t()).float()
            zt = z.gather(1, t_arg[k:k2, None]).squeeze(1)
            for ti, it in enumerate(inv_temps):
                zs = z * it
                lp_t = zt * it - torch.logsumexp(zs, dim=-1)
                lp_win[k:k2, ti] = lp_t.cpu().numpy()
        lp_chunks.append(lp_win)

    if lp_chunks:
        lp_all = np.concatenate(lp_chunks, axis=0)
        bytes_all = np.concatenate(byte_chunks, axis=0)
    else:
        lp_all = np.zeros((0, nT), dtype=np.float32)
        bytes_all = np.zeros((0,), dtype=np.float64)
    return lp_all, bytes_all


def calibrate_solo_temperature(lp_np: np.ndarray, bytes_np: np.ndarray, temp_grid, device, world):
    """Exact optimal solo temperature T* minimizing holdout tool_args BPB."""
    nT = len(temp_grid)
    nll_sum = np.zeros((nT,), dtype=np.float64)
    if lp_np.shape[0] > 0:
        nll_sum = (-lp_np.astype(np.float64)).sum(axis=0)
    b_sum = float(bytes_np.sum())
    vec = torch.tensor(list(nll_sum) + [b_sum], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    vals = vec.cpu().numpy()
    nlls = vals[:nT]
    tot_b = float(vals[nT])
    if tot_b < 1.0:
        return 1.0, float("nan"), float("nan")
    bpbs = nlls / (tot_b * math.log(2.0))
    best_i = int(np.argmin(bpbs))
    raw_i = int(np.argmin(np.abs(np.asarray(temp_grid) - 1.0)))
    return float(temp_grid[best_i]), float(bpbs[best_i]), float(bpbs[raw_i])


@torch.no_grad()
def calibrate_k2_ensemble(lp_a: np.ndarray, lp_b: np.ndarray, bytes_np: np.ndarray, temp_grid, w_grid, device, world):
    """Exact globally optimal `(w_A*, T_A*, T_B*)` over the full 3D grid `[nW, nT, nT]` matching `_M.logits`'s
    `logaddexp(log(w_A) + log_softmax(z_A/T_A), log(1-w_A) + log_softmax(z_B/T_B))` identically."""
    assert lp_a.shape == lp_b.shape, f"Shape mismatch: {lp_a.shape} vs {lp_b.shape}"
    nN, nT = lp_a.shape
    nW = len(w_grid)
    nll_grid = torch.zeros((nW, nT, nT), dtype=torch.float64, device=device)
    log_wa = torch.tensor([math.log(max(1e-12, float(w))) for w in w_grid], dtype=torch.float32, device=device)
    log_wb = torch.tensor([math.log(max(1e-12, 1.0 - float(w))) for w in w_grid], dtype=torch.float32, device=device)

    chunk = 4096
    for i in range(0, nN, chunk):
        j = min(nN, i + chunk)
        la = torch.from_numpy(lp_a[i:j]).to(device=device, dtype=torch.float32)  # [C, nT]
        lb = torch.from_numpy(lp_b[i:j]).to(device=device, dtype=torch.float32)  # [C, nT]
        for wi, w in enumerate(w_grid):
            if w >= 1.0 - 1e-9:
                s = (-la.double()).sum(dim=0)  # [nT]
                nll_grid[wi] += s[:, None]
            elif w <= 1e-9:
                s = (-lb.double()).sum(dim=0)  # [nT]
                nll_grid[wi] += s[None, :]
            else:
                mix = torch.logaddexp(la[:, :, None] + log_wa[wi], lb[:, None, :] + log_wb[wi])  # [C, nT, nT]
                nll_grid[wi] += (-mix.double()).sum(dim=0)

    b_tot = torch.tensor([float(bytes_np.sum())], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(nll_grid, op=dist.ReduceOp.SUM)
        dist.all_reduce(b_tot, op=dist.ReduceOp.SUM)

    tot_bytes = float(b_tot.item())
    if tot_bytes < 1.0:
        return {
            "best_w_a": 0.5,
            "best_w_b": 0.5,
            "best_T_a": 1.0,
            "best_T_b": 1.0,
            "best_ens_bpb": float("nan"),
            "solo_a_bpb": float("nan"),
            "solo_a_T": 1.0,
            "solo_b_bpb": float("nan"),
            "solo_b_T": 1.0,
            "eq50_raw_bpb": float("nan"),
            "ens_gain_vs_best_solo": 0.0,
            "tot_holdout_arg_bytes": 0.0,
        }
    bpb_grid = (nll_grid / (tot_bytes * math.log(2.0))).cpu().numpy()  # [nW, nT, nT]
    flat_idx = int(np.argmin(bpb_grid))
    wi, ia, ib = np.unravel_index(flat_idx, bpb_grid.shape)

    # Also extract best solo A (w=1) and solo B (w=0) and uncalibrated 50/50 (T=1,1)
    i1 = int(np.argmin(np.abs(np.asarray(temp_grid) - 1.0)))
    w_arr = np.asarray(w_grid, dtype=np.float64)
    iw_a = int(np.argmax(w_arr))
    iw_b = int(np.argmin(w_arr))
    iw_half = int(np.argmin(np.abs(w_arr - 0.5)))

    solo_a_bpb = float(bpb_grid[iw_a, :, 0].min())
    solo_a_T = float(temp_grid[int(np.argmin(bpb_grid[iw_a, :, 0]))])
    solo_b_bpb = float(bpb_grid[iw_b, 0, :].min())
    solo_b_T = float(temp_grid[int(np.argmin(bpb_grid[iw_b, 0, :]))])
    eq50_raw_bpb = float(bpb_grid[iw_half, i1, i1])

    return {
        "best_w_a": float(w_grid[wi]),
        "best_w_b": float(1.0 - float(w_grid[wi])),
        "best_T_a": float(temp_grid[ia]),
        "best_T_b": float(temp_grid[ib]),
        "best_ens_bpb": float(bpb_grid[wi, ia, ib]),
        "solo_a_bpb": solo_a_bpb,
        "solo_a_T": solo_a_T,
        "solo_b_bpb": solo_b_bpb,
        "solo_b_T": solo_b_T,
        "eq50_raw_bpb": eq50_raw_bpb,
        "ens_gain_vs_best_solo": float(bpb_grid[wi, ia, ib] - min(solo_a_bpb, solo_b_bpb)),
        "tot_holdout_arg_bytes": float(tot_bytes),
    }


# ----------------------------------------- Multi-Horizon Frobenius-Sphere SWA + BEMA Extrapolation
@torch.no_grad()
def capture_folded_snapshot_cpu(model):
    """Capture BF16 CPU state_dict with SurfaceEmbedding folded cleanly into embed.weight."""
    snap = {}
    for k, v in model.state_dict().items():
        if k == "surface_rows":
            continue
        if k == "embed.weight" and model.surface_rows is not None:
            V = v.shape[0]
            idx = torch.arange(V, device=v.device, dtype=torch.long)
            folded = LEX.surface_embed(idx, v.data, model.surface_rows)
            snap[k] = folded.detach().to(device="cpu", dtype=torch.bfloat16)
        else:
            snap[k] = v.detach().to(device="cpu", dtype=torch.bfloat16)
    return snap


@torch.no_grad()
def build_sphere_swa_state(snaps, weights, sphere_keys, device=None):
    """Frobenius-Sphere SWA: re-project MuonH/AdamH 2D matrices onto target Frobenius norm ||W_last||_F.
    Runs key-by-key on `device` (CUDA on H100 -> <0.2s vs ~60s under torchrun OMP_NUM_THREADS=1; sr-58)."""
    assert len(snaps) == len(weights) and len(snaps) >= 1
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    last = snaps[-1]
    dev = device if device is not None else torch.device("cpu")
    out = {}
    for k in last.keys():
        acc = torch.zeros(last[k].shape, dtype=torch.float32, device=dev)
        for s, wi in zip(snaps, w):
            acc.add_(s[k].to(device=dev, dtype=torch.float32), alpha=float(wi))
        if k in sphere_keys and acc.ndim == 2:
            target_n = torch.linalg.matrix_norm(last[k].to(device=dev, dtype=torch.float32)).clamp(min=1e-10)
            cur_n = torch.linalg.matrix_norm(acc).clamp(min=1e-10)
            acc.mul_(target_n / cur_n)
        out[k] = acc.to(device="cpu", dtype=torch.bfloat16)
    return out


@torch.no_grad()
def build_sphere_bema_state(swa_state, last_state, anchor_state, alpha: float, sphere_keys, device=None):
    """Sphere-reprojected BEMA (`Block & Zhang 2025`, arXiv:2508.00180, DIGEST_02 §6.4):
        theta_BEMA = swa_state + alpha * (theta_T - theta_anchor)
    removes river-valley iterate lag while preserving exact Frobenius sphere radius on 2D MuonH/AdamH matrices.
    """
    dev = device if device is not None else torch.device("cpu")
    out = {}
    a = float(alpha)
    for k in last_state.keys():
        sw = swa_state[k].to(device=dev, dtype=torch.float32)
        la = last_state[k].to(device=dev, dtype=torch.float32)
        an = anchor_state[k].to(device=dev, dtype=torch.float32)
        acc = sw + a * (la - an)
        if k in sphere_keys and acc.ndim == 2:
            target_n = torch.linalg.matrix_norm(la).clamp(min=1e-10)
            cur_n = torch.linalg.matrix_norm(acc).clamp(min=1e-10)
            acc.mul_(target_n / cur_n)
        out[k] = acc.to(device="cpu", dtype=torch.bfloat16)
    return out


class PowerEMATracker:
    """Continuous-time EDM2 Power-EMA (`Karras et al. 2024`, arXiv:2312.02696; crediting `@sr-40 #8b49e46`,
    `@sr-57 #1ef4f49`). Maintains rank-0 CPU FP32 accumulators updated at arbitrary discrete times t_k > 0:
        beta_k = (t_{k-1} / t_k)^(gamma + 1),   theta_ema <- beta_k * theta_ema + (1 - beta_k) * theta_k
    which telescopes exactly to continuous power-law weights w_i = (t_i^(gamma+1) - t_{i-1}^(gamma+1)) / t_K^(gamma+1).
    """

    def __init__(self, gammas=(("pema15", 2.84), ("pema20", 1.94))):
        self.gammas = [(str(name), float(g)) for name, g in gammas]
        self.states = {name: None for name, _ in self.gammas}
        self.prev_t = 0.0
        self.n_updates = 0

    @torch.no_grad()
    def update(self, snap_bf16: dict, cur_t: float):
        t = float(cur_t)
        if t <= 0.0 or t <= self.prev_t:
            return
        if self.n_updates == 0:
            for name, _ in self.gammas:
                self.states[name] = {k: v.to(device="cpu", dtype=torch.float32).clone() for k, v in snap_bf16.items()}
        else:
            ratio = self.prev_t / t
            for name, g in self.gammas:
                beta = float(ratio ** (g + 1.0))
                one_minus = 1.0 - beta
                st = self.states[name]
                for k, v in snap_bf16.items():
                    st[k].mul_(beta).add_(v.to(device="cpu", dtype=torch.float32), alpha=one_minus)
        self.prev_t = t
        self.n_updates += 1

    @torch.no_grad()
    def export_candidates(self, ref_bf16: dict, retract_keys: set, device=None):
        """Return raw (`pema20`, `pema15`) and Frobenius-retracted (`sph_pema20`, `sph_pema15`) BF16 CPU dicts."""
        if self.n_updates < 2:
            return []
        dev = device if device is not None else torch.device("cpu")
        sph_cands = []
        raw_cands = []
        for name, _ in reversed(self.gammas):  # pema20 first, then pema15
            st = self.states[name]
            if st is None:
                continue
            raw_out = {}
            sph_out = {}
            for k, ref_t in ref_bf16.items():
                acc = st[k].to(device=dev, dtype=torch.float32)
                raw_out[k] = acc.to(device="cpu", dtype=torch.bfloat16)
                if k in retract_keys and acc.ndim == 2:
                    target_n = torch.linalg.matrix_norm(ref_t.to(device=dev, dtype=torch.float32)).clamp(min=1e-10)
                    cur_n = torch.linalg.matrix_norm(acc).clamp(min=1e-10)
                    acc = acc * (target_n / cur_n)
                sph_out[k] = acc.to(device="cpu", dtype=torch.bfloat16)
            sph_cands.append((f"sph_{name}", sph_out))
            raw_cands.append((name, raw_out))
        return sph_cands + raw_cands


def wsd_lr_mult(
    frac: float,
    warmup: float = 0.02,
    decay_start: float = 0.72,
    min_ratio: float = 0.015,
    decay_shape: str = "1-sqrt",
) -> float:
    """Straight-to-Zero WSD schedule (`Hagele 2024`, `Bergsma 2025`, `Singh 2026`)."""
    f = min(1.0, max(0.0, float(frac)))
    if warmup > 0.0 and f < warmup:
        return max(1e-3, f / warmup)
    if f <= decay_start:
        return 1.0
    t = min(1.0, max(0.0, (f - decay_start) / max(1e-6, 1.0 - decay_start)))
    if decay_shape == "1-sqrt":
        s = 1.0 - math.sqrt(t)
    elif decay_shape == "power15":
        s = (1.0 - t) ** 1.5
    else:
        s = 1.0 - t
    return float(min_ratio + (1.0 - min_ratio) * s)


def resolve_data_dirs(data_arg: str):
    """Support both judge standard `--data /data` and `--data /data/train`."""
    if os.path.isfile(os.path.join(data_arg, "train", "tokens.bin")):
        train_dir = os.path.join(data_arg, "train")
        root_dir = data_arg
    elif os.path.isfile(os.path.join(data_arg, "tokens.bin")):
        train_dir = data_arg
        root_dir = os.path.dirname(os.path.abspath(data_arg))
    else:
        raise FileNotFoundError(f"Could not find tokens.bin under {data_arg} or {data_arg}/train")

    tok_candidates = [
        os.path.join(root_dir, "tokenizer", "tokenizer.json"),
        os.path.join(root_dir, "tokenizer.json"),
        os.path.join(train_dir, "tokenizer.json"),
        os.environ.get("NANOTB_TOKENIZER", ""),
        "/data/tokenizer/tokenizer.json",
        "/task/tokenizer/tokenizer.json",
        "/data/tokenizer.json",
    ]
    for p in tok_candidates:
        if not p:
            continue
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if os.path.isfile(p):
            return train_dir, p
    raise FileNotFoundError(f"Could not find source tokenizer.json in {tok_candidates}")


# --------------------------------------------------- Step-0 Peak-VRAM Preflight for Member B
def run_member_b_preflight(cfg_b: dict, b_local: int, seq_len: int, ce_chunk: int, device: torch.device, log, world: int = 1):
    """Verify Member B peak (T_max, B_max) FA3 + ChunkedWeightedCE + MuonH step on CUDA before Member A runs
    (KNOWN_FAILURES #7: catches OOM / FA3 / dtype crashes in < 5s instead of after 3 hours).
    Auto-enables `checkpoint_layers=True` (DDP-synced across all ranks) if uncheckpointed peak VRAM > 62 GB or OOMs."""
    if device.type != "cuda":
        return

    def _probe_once(use_ckpt: bool):
        cfg_try = dict(cfg_b)
        cfg_try["checkpoint_layers"] = bool(use_ckpt)
        cfg_try["checkpoint_all"] = bool(use_ckpt)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        m_b = M.build_model(cfg_try)
        m_b.init_weights(999)
        m_b.to(device)
        opt_b = MuonHAdamW(m_b, embed_wd=0.0, aurora=True)
        N = b_local * seq_len
        g = torch.Generator(device=device).manual_seed(1234)
        ids = torch.randint(0, int(cfg_try["vocab"]), (N,), generator=g, device=device, dtype=torch.long)
        tgt = torch.randint(0, int(cfg_try["vocab"]), (N,), generator=g, device=device, dtype=torch.long)
        w_tok = torch.ones((N,), device=device, dtype=torch.float32)
        cu = torch.arange(0, N + 1, seq_len, device=device, dtype=torch.int32)
        gW = torch.empty_like(m_b.lm_head.weight)

        h = m_b.hidden(ids, cu, seq_len)
        loss = ChunkedWeightedCE.apply(h, m_b.lm_head.weight, tgt, w_tok, ce_chunk, gW, 0.08, 1.0, False)
        m_b.lm_head.weight.grad = gW
        loss.backward()
        opt_b.step(1e-4, 1e-4, cur_beta2=0.95, lr_mult=1.0)
        torch.cuda.synchronize(device)
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        loss_v = float(loss.detach().item())
        assert math.isfinite(loss_v), f"Member B preflight produced non-finite loss: {loss_v}"
        del m_b, opt_b, ids, tgt, w_tok, cu, gW, h, loss
        gc.collect()
        torch.cuda.empty_cache()
        return peak_gb, loss_v

    t_pf = time.perf_counter()
    need_ckpt = 1 if cfg_b.get("checkpoint_layers", False) else 0
    peak_gb = 0.0
    loss_v = 0.0
    if not need_ckpt:
        try:
            peak_gb, loss_v = _probe_once(False)
            if peak_gb > 62.0:
                need_ckpt = 1
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            need_ckpt = 1
    if world > 1:
        t_flag = torch.tensor([need_ckpt], dtype=torch.int32, device=device)
        dist.all_reduce(t_flag, op=dist.ReduceOp.MAX)
        need_ckpt = int(t_flag.item())
    if need_ckpt:
        cfg_b["checkpoint_layers"] = True
        cfg_b["checkpoint_all"] = True
        peak_gb, loss_v = _probe_once(True)
    log(
        f"Member B CUDA preflight OK in {time.perf_counter() - t_pf:.1f}s | "
        f"checkpoint_layers={cfg_b.get('checkpoint_layers', False)} "
        f"N={b_local * seq_len} peak_vram={peak_gb:.2f}GB loss={loss_v:.4f}"
    )


# --------------------------------------------------- Core Single-Member Training + SWA/BEMA
def train_one_member(
    *,
    member_tag: str,
    member_file: str,
    cfg: dict,
    muon_lr: float,
    adam_lr: float,
    member_seed: int,
    member_deadline: float,
    swa_reserve_s: float,
    hard_exit_deadline: float,
    args,
    ctok,
    tagger,
    toks,
    cats_mmap,
    offs,
    tok_byte_lens,
    embed_wd_vec,
    holdout_docs,
    holdout_set,
    train_probe_docs,
    p_inc,
    repo_ids,
    sess_hashes,
    shard_of,
    eff_shards,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    temp_grid: list,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    use_cuda: bool,
    smoke_mode: bool,
    t0: float,
    log,
):
    """Train one member (`A` or `B`) through WSD cooldown, Multi-Horizon Spherical SWA + BEMA selection,
    train-vs-holdout memorization gap audit, and exact holdout log-prob caching."""
    t_m0 = time.perf_counter()
    torch.manual_seed(member_seed)
    model = M.build_model(cfg)
    model.init_weights(member_seed)
    model.to(device)

    # Compile-away SurfaceEmbedding (folded cleanly into embed.weight before SWA & save)
    if args.surface_emb:
        surf_rows = LEX.build_surface_rows(
            ctok.pb,
            tagger.canon_lut,
            specials=(ctok.bos_id, ctok.eos_id, tagger.sh_id, tagger.eh_id, tagger.eot_id),
        )
        model.set_surface_rows(surf_rows)
        n_shared = int((surf_rows != torch.arange(ctok.vocab_size)[:, None]).any(dim=1).sum().item())
        log(f"[{member_tag}] SurfaceEmbedding enabled: {n_shared}/{ctok.vocab_size} tokens share lexical channels")

    pc = model.param_counts()
    log(
        f"[{member_tag}] arch={cfg['arch']} total={pc['total_params']/1e6:.2f}M "
        f"non_emb={pc['non_embed_params']/1e6:.2f}M "
        f"logical_non_emb={pc.get('logical_non_embed_activations', pc['non_embed_params'])/1e6:.2f}M"
    )

    # Optional training-only <tool_args> t+2 MTP auxiliary head (kept outside model.state_dict())
    mtp_head = MTPHead(int(cfg["hidden"])).to(device) if args.mtp_weight > 0.0 else None

    if use_ddp:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        if mtp_head is not None:
            for p in mtp_head.parameters():
                dist.broadcast(p.data, src=0)

    # Member-specific CUDA kernel autotuning & torch.compile
    if use_cuda and cfg["arch"] == "inkling2" and (not smoke_mode):
        at_info = M.autotune_inkling_attn(
            device,
            N=args.seq_len,
            H=int(cfg["heads"]),
            KV=int(cfg["kv_heads"]),
            hd=int(cfg["head_dim"]),
            d_rel=int(cfg["d_rel"]),
            rel_ext=int(cfg["rel_extent"]),
            window=int(cfg["sliding_window_size"]),
        )
        log(f"[{member_tag}] Inkling attention autotuner: {at_info}")

    if args.compile and use_cuda:
        t_c0 = time.perf_counter()
        if cfg["arch"] == "inkling2":
            M.compile_blocks()
        else:
            M.compile_qwen_blocks()
        global _adamh_c
        _adamh_c = torch.compile(_adamh)
        log(f"[{member_tag}] torch.compile hooks registered in {time.perf_counter() - t_c0:.2f}s")

    opt = MuonHAdamW(
        model,
        embed_wd_vec=embed_wd_vec,
        embed_wd=args.embed_wd,
        aurora=bool(args.aurora),
        beta2=args.beta2_start,
        extra_adam_params=list(mtp_head.parameters()) if mtp_head is not None else None,
    )
    sphere_keys = set()
    muon_id_set = {id(p) for p in opt.muon}
    for name, p in model.named_parameters():
        if p is model.lm_head.weight or id(p) in muon_id_set:
            sphere_keys.add(name)
    log(
        f"[{member_tag}] MuonHAtom: muon={len(opt.muon)} (aurora={sum(opt.muon_is_aurora)}) "
        f"adam_other={len(opt.other_adam)} sphere_keys={len(sphere_keys)}"
    )

    # Data pipeline: GoldenEpochResampler + StageLoader with unique per-member seed
    resampler = DP.GoldenEpochResampler(p_inc, repo_ids, holdout_set, member_seed + 2025)
    epoch_cache = {}
    eff_B = max(world, int(args.batch))
    assert eff_B % world == 0, f"batch={eff_B} must be divisible by world={world}"
    ctx_warmup = min(8192, max(128, args.seq_len // 4))

    def pack_fn(T_win, ep):
        return DP.pack_epoch_sharded_bins(
            offs=offs,
            T=T_win,
            shard_of=shard_of,
            eff_shards=eff_shards,
            resampler=resampler,
            sess_hashes=sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=ctx_warmup,
            epoch=ep,
        )

    loader = DP.StageLoader(
        toks=toks,
        cats_mmap=cats_mmap,
        T=args.seq_len,
        B=eff_B,
        rank=rank,
        world=world,
        data_seed=member_seed + 6060,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        work_match_block=args.work_match_block,
        epoch_cache=epoch_cache,
        pack_fn=pack_fn,
        start_ep=0,
        start_frac=0.0,
        autostart=True,
        orphan_damp=bool(args.orphan_damp),
        orphan_prefix=args.orphan_prefix,
        damp_sys_after_p1=bool(args.damp_sys_after_p1),
    )

    # 11-Category role-weight LUTs (0..10; cat=0 floor >= 0.25 per zhongyu 2026; cat=10 IBD-Mask/sys_ep1 = 0.06)
    orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
    w_tool_lut = torch.tensor(
        [args.w_tool, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
        device=device,
    )
    w_dead_lut = torch.tensor(
        [0.0, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_ibd],
        dtype=torch.float32,
        device=device,
    )
    w_ctx_lut = torch.tensor(
        [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
        device=device,
    )
    w_src_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0, 0.0],
        dtype=torch.float32,
        device=device,
    )
    w_args_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_args_synth, args.w_args_copy, 0.0, args.w_args_copy * orphan_w, 0.0],
        dtype=torch.float32,
        device=device,
    )

    # Training loop deadline leaves `swa_reserve_s` inside `member_deadline`
    t_loop0 = time.perf_counter()
    loop_deadline = max(t_loop0 + 2.0, member_deadline - swa_reserve_s)
    train_span = max(1.0, loop_deadline - t_loop0)

    swa_snaps = []
    swa_fracs = []
    anchor_snap = None
    pema_tracker = PowerEMATracker() if rank == 0 else None
    pema_targets = np.linspace(0.10, 0.99, 36).tolist() if not smoke_mode else [0.50]
    next_pema_idx = 0
    if args.swa_max_snaps > 1:
        swa_targets = np.linspace(args.swa_start_frac, 0.995, args.swa_max_snaps).tolist()
    else:
        swa_targets = [0.99]
    next_swa_idx = 0
    eval_milestones = [0.55, 0.80] if not smoke_mode else []
    next_eval_idx = 0

    gW_buf = torch.empty_like(model.lm_head.weight)
    step = 0
    toks_seen = 0
    loss_ema = None
    step_t0 = time.perf_counter()
    curve_path = os.path.join(args.out, f"train_curve_{member_tag}.jsonl")

    model.train()
    try:
        while True:
            if rank == 0:
                now = time.perf_counter()
                if args.max_steps > 0:
                    frac = float(step) / float(args.max_steps)
                    stop_flag = 1 if (step >= args.max_steps or now >= loop_deadline) else 0
                else:
                    frac = min(1.0, max(0.0, (now - t_loop0) / train_span))
                    stop_flag = 1 if now >= loop_deadline else 0
                ctrl = [frac, float(stop_flag)]
            else:
                ctrl = [0.0, 0.0]

            if use_ddp:
                ctrl_t = torch.tensor(ctrl, dtype=torch.float64, device=device)
                dist.broadcast(ctrl_t, src=0)
                frac, stop_flag = float(ctrl_t[0].item()), int(ctrl_t[1].item())
            else:
                frac, stop_flag = ctrl[0], int(ctrl[1])

            if stop_flag:
                break

            # 1-sqrt Straight-to-Zero WSD LR schedule
            lr_mult = wsd_lr_mult(
                frac,
                warmup=args.warmup_frac,
                decay_start=args.decay_start,
                min_ratio=args.min_lr_ratio,
                decay_shape=args.decay_shape,
            )
            cur_muon_lr = muon_lr * lr_mult
            cur_adam_lr = adam_lr * lr_mult

            # Cooldown AdamH/AdamW beta2 ramp: 0.95 -> 0.985 (Dremov et al. 2025)
            if frac > args.decay_start:
                b2_t = min(1.0, (frac - args.decay_start) / max(1e-6, 1.0 - args.decay_start))
                cur_b2 = args.beta2_start + b2_t * (args.beta2_end - args.beta2_start)
            else:
                cur_b2 = args.beta2_start

            # Annealed Reverse-KL ConfPenalty-CE (beta_conf -> 0.0 before late SWA for exact Bayes calibration)
            if args.beta_conf > 0.0 and frac < args.conf_zero_frac:
                if frac <= args.conf_decay_start:
                    cur_beta_conf = args.beta_conf
                else:
                    c_t = (frac - args.conf_decay_start) / max(1e-6, args.conf_zero_frac - args.conf_decay_start)
                    cur_beta_conf = args.beta_conf * max(0.0, 1.0 - c_t)
            else:
                cur_beta_conf = 0.0

            # Annealed t+2 MTP weight
            if mtp_head is not None and frac < args.mtp_zero_frac:
                cur_mtp_w = args.mtp_weight * (1.0 - frac / max(1e-6, args.mtp_zero_frac))
            else:
                cur_mtp_w = 0.0

            # Annealed anti-memorization dropout (emb + mlp + stochastic depth)
            if frac < args.drop_zero_frac:
                d_scale = 1.0 - frac / max(1e-6, args.drop_zero_frac)
                model.set_dropout(
                    args.emb_drop_max * d_scale,
                    args.mlp_drop_max * d_scale,
                    args.drop_path_max * d_scale,
                )
            else:
                model.set_dropout(0.0, 0.0, 0.0)

            # Anneal dead/context weights slightly in cooldown while preserving cat=0 >= 0.25 floor (zhongyu 2026)
            if frac > args.anneal_start:
                a_t = min(1.0, (frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start))
                dead_s = 1.0 - a_t * (1.0 - anneal_min)
                ctx_s = 1.0 - a_t * (1.0 - max(0.45, anneal_min))
            else:
                dead_s = 1.0
                ctx_s = 1.0
            w_lut = w_args_lut + w_src_lut + w_tool_lut + w_ctx_lut * ctx_s + w_dead_lut * dead_s

            # Capture BEMA anchor snapshot at cooldown start
            if anchor_snap is None and frac >= args.decay_start:
                if rank == 0:
                    anchor_snap = capture_folded_snapshot_cpu(model)
                    log(f"[{member_tag}] BEMA anchor captured at step={step} frac={frac:.3f}")
                else:
                    anchor_snap = True

            # Fetch next pre-pinned batch
            ids, cu, mx, _pos, _dk, tgt, cat, val = loader.next(device)
            cat_l = cat.long().clamp(0, 10)
            w_tok = w_lut[cat_l] * val.float()

            # Zero grads
            for p in model.parameters():
                p.grad = None
            if mtp_head is not None:
                for p in mtp_head.parameters():
                    p.grad = None

            # Forward + in-place ChunkedWeightedCE (+Copy-Safe ConfPenalty-CE: beta=0 on cat==7 args_copy)
            h = model.hidden(ids, cu, mx)
            if cur_beta_conf > 0.0 and args.conf_copy_safe:
                beta_arg = (cat_l != 7).to(dtype=torch.float32) * float(cur_beta_conf)
            else:
                beta_arg = cur_beta_conf
            loss_ce = ChunkedWeightedCE.apply(
                h, model.lm_head.weight, tgt, w_tok, args.ce_chunk, gW_buf, beta_arg, 1.0, False
            )

            # Optional annealed training-only t+2 MTP strictly on <tool_args> (cats 6 & 7) within same doc
            if cur_mtp_w > 0.0 and h.shape[0] > 2:
                m_arg2 = (
                    ((cat_l[1:] == 6) | (cat_l[1:] == 7))
                    & val[:-1]
                    & val[1:]
                    & (ids[:-1] != ctok.eos_id)
                    & (tgt[:-1] != ctok.eos_id)
                )
                idx2 = torch.nonzero(m_arg2, as_tuple=False).squeeze(1)
                if idx2.numel() >= 8:
                    h2 = mtp_head(h[idx2])
                    tgt2 = tgt[idx2 + 1]
                    w2 = torch.ones((idx2.numel(),), device=device, dtype=torch.float32)
                    loss_mtp = ChunkedWeightedCE.apply(
                        h2, model.lm_head.weight, tgt2, w2, args.ce_chunk, gW_buf, 0.0, cur_mtp_w, True
                    )
                    loss = loss_ce + loss_mtp
                else:
                    loss = loss_ce
            else:
                loss = loss_ce

            # Overlap lm_head grad all-reduce with entire trunk backward!
            model.lm_head.weight.grad = gW_buf
            h_head = dist.all_reduce(gW_buf, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            loss.backward()

            # Guarantee identical grad-tensor lists across all DDP ranks (e.g. if a rank skips MTP or gate)
            for p in opt.muon:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            for p in opt.adam_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)

            # Coalesced async all-reduce for MuonH and AdamW groups
            h_muon = allreduce_group(opt.muon, world)
            h_adam = allreduce_group(opt.adam_params, world)

            def _wait(grp):
                if grp == "muon":
                    finish_allreduce(h_muon)
                elif grp == "head":
                    if h_head is not None:
                        h_head.wait()
                elif grp == "adam":
                    finish_allreduce(h_adam)

            opt_stats = opt.step(cur_muon_lr, cur_adam_lr, cur_beta2=cur_b2, lr_mult=lr_mult, wait=_wait)

            step += 1
            toks_seen += eff_B * args.seq_len
            loss_val = float(loss_ce.detach().item())
            loss_ema = loss_val if loss_ema is None else (0.95 * loss_ema + 0.05 * loss_val)

            # Update continuous-time EDM2 Power-EMA on rank 0 (CPU FP32, 0 GPU VRAM)
            step_snap_cache = None
            if next_pema_idx < len(pema_targets) and frac >= pema_targets[next_pema_idx]:
                if rank == 0 and pema_tracker is not None:
                    step_snap_cache = capture_folded_snapshot_cpu(model)
                    pema_tracker.update(step_snap_cache, float(max(1, step)))
                while next_pema_idx < len(pema_targets) and frac >= pema_targets[next_pema_idx]:
                    next_pema_idx += 1

            # Capture SWA snapshot on tail cooldown schedule
            while next_swa_idx < len(swa_targets) and frac >= swa_targets[next_swa_idx]:
                if rank == 0:
                    snap_cur = step_snap_cache if step_snap_cache is not None else capture_folded_snapshot_cpu(model)
                    step_snap_cache = snap_cur
                    swa_snaps.append(snap_cur)
                    swa_fracs.append(frac)
                    log(
                        f"[{member_tag}] SWA snap #{len(swa_snaps)} at step={step} frac={frac:.3f} "
                        f"lr={cur_muon_lr:.5f} beta_conf={cur_beta_conf:.4f} b2={cur_b2:.4f}"
                    )
                next_swa_idx += 1

            # Periodic logging
            if step == 1 or step % args.log_every == 0:
                dt_win = max(1e-6, time.perf_counter() - step_t0)
                n_log_steps = 1 if step == 1 else args.log_every
                tok_s = (n_log_steps * eff_B * args.seq_len) / dt_win
                step_t0 = time.perf_counter()
                ep_cur, ep_frac = loader.cursor_state(step)
                gn_m = float(opt_stats["gnorm_muon"].item())
                gn_h = float(opt_stats["gnorm_head"].item())
                log(
                    f"[{member_tag}] step={step:5d} frac={frac:.3f} ep={ep_cur + ep_frac:.2f} "
                    f"loss={loss_val:.4f} ema={loss_ema:.4f} lr={cur_muon_lr:.5f} b_conf={cur_beta_conf:.3f} "
                    f"b2={cur_b2:.3f} gn=({gn_m:.2f},{gn_h:.2f}) tok/s={tok_s/1e6:.3f}M toks={toks_seen/1e9:.3f}B"
                )
                if rank == 0:
                    with open(curve_path, "a", encoding="utf-8") as cf:
                        cf.write(
                            json.dumps(
                                {
                                    "member": member_tag,
                                    "step": step,
                                    "wall_s": round(time.perf_counter() - t0, 2),
                                    "frac": round(frac, 4),
                                    "epoch": round(ep_cur + ep_frac, 4),
                                    "loss": round(loss_val, 5),
                                    "loss_ema": round(loss_ema, 5),
                                    "lr": round(cur_muon_lr, 6),
                                    "beta_conf": round(cur_beta_conf, 4),
                                    "beta2": round(cur_b2, 4),
                                    "tok_per_s": round(tok_s, 1),
                                    "toks_seen": int(toks_seen),
                                }
                            )
                            + "\n"
                        )

            # Mid-run unseen-repo holdout vs train-probe memorization gap check
            if next_eval_idx < len(eval_milestones) and frac >= eval_milestones[next_eval_idx]:
                t_ev0 = time.perf_counter()
                with M.eager_blocks():
                    h_args, h_all = eval_docs_agentic_bpb(
                        model, toks, cats_mmap, offs, holdout_docs, tok_byte_lens,
                        args.seq_len, device, rank, world, ctok.eos_id,
                    )
                    tp_args, tp_all = eval_docs_agentic_bpb(
                        model, toks, cats_mmap, offs, train_probe_docs, tok_byte_lens,
                        args.seq_len, device, rank, world, ctok.eos_id,
                    )
                log(
                    f"[{member_tag}] MID-EVAL frac={frac:.2f} step={step} ({time.perf_counter() - t_ev0:.1f}s) | "
                    f"holdout_args={h_args:.5f} train_args={tp_args:.5f} gap={h_args - tp_args:+.5f} "
                    f"(all: hold={h_all:.5f} train={tp_all:.5f})"
                )
                model.train()
                next_eval_idx += 1
    finally:
        loader.stop()

    # Post-training: uncompile blocks for variable-length eval + fold SurfaceEmbedding + GPU-accelerated Sphere-SWA/BEMA
    M.uncompile_blocks()
    log(f"[{member_tag}] Loop done step={step} toks={toks_seen/1e9:.3f}B; running fold + Sphere-SWA/BEMA...")
    model.set_dropout(0.0, 0.0, 0.0)
    model.eval()
    model.fold_surface_rows()

    if rank == 0:
        final_snap = capture_folded_snapshot_cpu(model)
        if pema_tracker is not None:
            pema_tracker.update(final_snap, float(max(1, step + 1 if pema_tracker.prev_t >= step else step)))
        if not swa_snaps or (swa_fracs and swa_fracs[-1] < 0.999):
            swa_snaps.append(final_snap)
            swa_fracs.append(1.0)
        n_s = len(swa_snaps)
        retract_all_keys = set(sphere_keys) | {"embed.weight"}
        cands = [("last", final_snap)]
        # Put strongest multi-epoch candidates first (EDM2 Frobenius-retracted Power-EMA, then Sphere-SWA/BEMA)
        pema_cands = pema_tracker.export_candidates(final_snap, retract_all_keys, device=device) if pema_tracker is not None else []
        for pname, pst in pema_cands:
            if pname.startswith("sph_"):
                cands.append((pname, pst))
        sph8 = None
        if n_s >= 2:
            kk8 = min(8, n_s)
            sph8 = build_sphere_swa_state(swa_snaps[-kk8:], [1.0] * kk8, sphere_keys, device=device)
            cands.append((f"sph_tail{kk8}_unif", sph8))
            cands.append((f"sph_all_rec{kk8}", build_sphere_swa_state(swa_snaps[-kk8:], [1.0] * kk8, retract_all_keys, device=device)))
            # sr-59 verified 50/50 blend between SWA and final iterate
            cands.append(("blend50_last", build_sphere_swa_state([sph8, final_snap], [0.5, 0.5], sphere_keys, device=device)))
            # Block & Zhang 2025 BEMA lag-corrected extrapolation
            if isinstance(anchor_snap, dict):
                cands.append(("bema_a15", build_sphere_bema_state(sph8, final_snap, anchor_snap, 0.15, sphere_keys, device=device)))
            for pname, pst in pema_cands:
                if not pname.startswith("sph_"):
                    cands.append((pname, pst))
            for k in (4, 12, n_s):
                kk = min(k, n_s)
                if kk >= 2 and not any(c[0] == f"sph_tail{kk}_unif" for c in cands):
                    cands.append((f"sph_tail{kk}_unif", build_sphere_swa_state(swa_snaps[-kk:], [1.0] * kk, sphere_keys, device=device)))
            if n_s >= 3:
                cands.append((f"sph_tail{n_s}_lin", build_sphere_swa_state(swa_snaps, list(range(1, n_s + 1)), sphere_keys, device=device)))
            # Straight Euclidean chord average (guard alongside Frobenius Sphere-SWA; sr-39 #e1eb9f8)
            cands.append((f"chord_tail{kk8}_unif", build_sphere_swa_state(swa_snaps[-kk8:], [1.0] * kk8, set(), device=device)))
            if isinstance(anchor_snap, dict):
                cands.append(("bema_a30", build_sphere_bema_state(sph8, final_snap, anchor_snap, 0.30, sphere_keys, device=device)))
        else:
            for pname, pst in pema_cands:
                if not pname.startswith("sph_"):
                    cands.append((pname, pst))
        cand_names = [c[0] for c in cands]
    else:
        cands = []
        cand_names = []

    if use_ddp:
        obj = [cand_names]
        dist.broadcast_object_list(obj, src=0)
        cand_names = obj[0]

    best_name = "last"
    best_bpb = float("inf")
    best_state = None
    swa_results = {}
    eval_max_w = 2 if smoke_mode else 0
    swa_deadline = min(member_deadline - 20.0, hard_exit_deadline - 45.0)

    for ci, cname in enumerate(cand_names):
        # Always evaluate at least `last` (ci==0); gate remaining candidates by hard wall deadline
        if ci > 0:
            if rank == 0:
                skip = 1 if time.perf_counter() >= swa_deadline else 0
            else:
                skip = 0
            if use_ddp:
                sk_t = torch.tensor([skip], dtype=torch.int64, device=device)
                dist.broadcast(sk_t, src=0)
                skip = int(sk_t.item())
            if skip:
                log(f"[{member_tag}] SWA deadline reached after {ci}/{len(cand_names)} cands; keeping winner={best_name}")
                break

        if rank == 0:
            model.load_state_dict(cands[ci][1], strict=True)
        if use_ddp:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)

        h_args, h_all = eval_docs_agentic_bpb(
            model, toks, cats_mmap, offs, holdout_docs, tok_byte_lens,
            args.seq_len, device, rank, world, ctok.eos_id, max_windows_per_doc=eval_max_w,
        )
        swa_results[cname] = {"holdout_args_bpb": round(h_args, 6), "holdout_all_bpb": round(h_all, 6)}
        log(f"[{member_tag}] SWA cand {cname:18s}: holdout_args_bpb={h_args:.5f} (all={h_all:.5f})")
        cand_score = h_args if math.isfinite(h_args) else h_all
        if cand_score < best_bpb:
            best_bpb = cand_score
            best_name = cname
            if rank == 0:
                best_state = cands[ci][1]

    # Load winning weights across all ranks
    if rank == 0 and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    if use_ddp:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    # Exact holdout target log-probs over temp_grid (used for solo T* and exact K=2 calibration)
    lp_args, bytes_args = collect_member_args_logprobs(
        model, toks, cats_mmap, offs, holdout_docs, tok_byte_lens,
        args.seq_len, device, rank, world, ctok.eos_id, temp_grid, max_windows_per_doc=eval_max_w,
    )
    solo_T, solo_cal_bpb, solo_raw_bpb = calibrate_solo_temperature(lp_args, bytes_args, temp_grid, device, world)

    # Final memorization gap on train_probe_docs
    tp_args, tp_all = eval_docs_agentic_bpb(
        model, toks, cats_mmap, offs, train_probe_docs, tok_byte_lens,
        args.seq_len, device, rank, world, ctok.eos_id, max_windows_per_doc=eval_max_w,
    )
    log(
        f"[{member_tag}] WINNER={best_name} | holdout_args={best_bpb:.5f} (cal T={solo_T:.3f} -> {solo_cal_bpb:.5f}) "
        f"train_args={tp_args:.5f} mem_gap={best_bpb - tp_args:+.5f}"
    )

    # Save member checkpoint on rank 0
    if rank == 0:
        out_sd = {
            k: v.detach().to(device="cpu", dtype=torch.bfloat16)
            for k, v in model.state_dict().items()
            if k != "surface_rows"
        }
        m_path = os.path.join(args.out, member_file)
        torch.save({"config": cfg, "model": out_sd, "temp": solo_T}, m_path)
        log(f"[{member_tag}] Saved {m_path} ({os.path.getsize(m_path)/1e6:.1f} MB) | member_wall={time.perf_counter()-t_m0:.1f}s")

    if use_ddp:
        dist.barrier()

    summary = {
        "member": member_tag,
        "member_file": member_file,
        "arch": cfg["arch"],
        "steps": int(step),
        "toks_seen": int(toks_seen),
        "member_wall_s": round(time.perf_counter() - t_m0, 2),
        "param_counts": pc,
        "swa_winner": best_name,
        "holdout_args_bpb": round(best_bpb, 6),
        "solo_T": round(solo_T, 4),
        "solo_cal_args_bpb": round(solo_cal_bpb, 6),
        "train_args_bpb": round(tp_args, 6),
        "mem_gap": round(best_bpb - tp_args, 6),
        "swa_results": swa_results,
    }

    # Clean teardown before next member (KNOWN_FAILURES #6 & #8)
    if use_cuda:
        torch.cuda.synchronize(device)
    del model, opt, mtp_head, gW_buf, swa_snaps, cands, best_state, anchor_snap, pema_tracker
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    return summary, lp_args, bytes_args


# -------------------------------------------------------------------------------------- Main
def main():
    t0 = time.perf_counter()
    args = parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    use_ddp = world > 1
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch._dynamo.config.cache_size_limit = 64
        except Exception:
            pass
    else:
        device = torch.device("cpu")

    if use_ddp:
        backend = "nccl" if use_cuda else "gloo"
        pg_kwargs = {"backend": backend, "timeout": datetime.timedelta(seconds=600)}
        if use_cuda:
            try:
                dist.init_process_group(device_id=device, **pg_kwargs)
            except TypeError:
                dist.init_process_group(**pg_kwargs)
        else:
            dist.init_process_group(**pg_kwargs)

    def log(msg):
        if rank == 0:
            dt = time.perf_counter() - t0
            print(f"[{dt:7.1f}s] {msg}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    if _nanotb_clock is not None:
        _nanotb_clock.init(args.out)
        clock_budget = float(_nanotb_clock.budget_seconds())
    else:
        clock_budget = float(args.target_budget_s)

    if args.budget > 0:
        budget_s = min(float(args.budget), clock_budget)
    else:
        budget_s = min(float(args.target_budget_s), clock_budget)

    dev_score_reserve = min(float(args.dev_score_reserve_s), 0.15 * budget_s)
    calib_reserve = min(float(args.calib_reserve_s), 0.10 * budget_s)
    hard_exit_deadline = t0 + max(15.0, budget_s - dev_score_reserve)
    train_all_deadline = max(t0 + 10.0, hard_exit_deadline - calib_reserve)

    # Smoke-mode overrides for fast local CPU / 2-rank Gloo verification
    smoke_mode = bool(int(os.environ.get("EXP04_SMOKE", "0")))
    if smoke_mode:
        args.seq_len = 512
        args.batch = max(1, world)
        args.a_hidden, args.a_inter, args.a_layers = 64, 128, 9
        args.a_loop_start, args.a_loop_end, args.a_loop_passes = 3, 6, 3
        args.a_heads, args.a_kv_heads, args.a_head_dim = 6, 2, 16
        args.a_d_rel, args.a_rel_extent, args.a_window, args.a_loop_gate_rank = 8, 32, 32, 16
        args.b_hidden, args.b_inter, args.b_layers = 64, 128, 4
        args.b_heads, args.b_kv_heads, args.b_head_dim = 4, 2, 16
        args.b_window, args.b_global_every = 32, 2
        args.target_vocab = 1024
        args.tok_fit_docs = 64
        args.holdout_docs = 2
        args.train_probe_docs = 2
        args.ce_chunk = 256
        args.compile = 0
        args.preflight_b = 0
        args.log_every = 1
        args.decay_start = 0.40
        args.swa_start_frac = 0.50
        args.swa_max_snaps = 3
        args.member_swa_reserve_s = 15.0
        if args.max_steps <= 0:
            args.max_steps = 6

    log(
        f"sr-68 exp04 K2_FLAGSHIP START | member={args.member} world={world} device={device} "
        f"budget_s={budget_s:.1f} hard_exit={hard_exit_deadline-t0:.1f}s smoke={smoke_mode}"
    )

    # 1. Source corpus + overlapped async metadata scanner
    train_dir, src_tok_path = resolve_data_dirs(args.data)
    src_toks, src_offs = DP.load_source_tokens(train_dir)
    src_dec = DP.SourceDecoder(src_tok_path)
    meta_scanner = (
        DP.AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=(2.0 if smoke_mode else 360.0))
        if rank == 0
        else None
    )

    rng_pre = np.random.default_rng(args.seed + 777)
    n_src = len(src_offs)
    n_pre_hold = min(max(2, args.holdout_docs * 2), max(1, n_src // 10))
    pre_hold_src = set(rng_pre.choice(n_src, size=n_pre_hold, replace=False).tolist())

    # 2. Fit 32K CopyTikTok tokenizer on rank 0, share across ranks
    tok_path = os.path.join(args.out, "tokenizer.json")
    t_tok0 = time.perf_counter()
    if rank == 0:
        ctok = DP.fit_copy_tokenizer(
            src_toks,
            src_offs,
            src_dec,
            target_vocab=args.target_vocab,
            fit_docs=min(args.tok_fit_docs, max(4, n_src - len(pre_hold_src))),
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
        )
        ctok.save(tok_path)
        log(f"Tokenizer fitted in {time.perf_counter() - t_tok0:.1f}s | vocab={ctok.vocab_size}")
    if use_ddp:
        dist.barrier()
    if rank != 0:
        ctok = M.CopyTikTok.load(tok_path)

    # 3. Multi-rank parallel retokenization + 11-cat pre-tagging (with sr-56 fast tagger + IBD-Mask) + token counts
    toks, offs, doc_indices, retok_tmp_dir, retok_stats = DP.retokenize_corpus_parallel(
        src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
    )
    tagger = DP.ToolArgsTokenTagger(ctok)
    cats_mmap, pretag_s = DP.pretag_corpus_parallel(
        toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
    )
    tok_counts = DP.compute_token_counts_parallel(toks, ctok.vocab_size, rank, world, use_ddp)
    embed_wd_vec = build_freqband_wd_vec(tok_counts, args.embed_wd, device)
    probe_counts, w_tc_shell, w_reply, anneal_min = DP.probe_corpus_adaptation(cats_mmap, offs, args)
    n_freq = int((tok_counts >= 1000).sum())
    n_rare = int((tok_counts < 50).sum())
    log(
        f"Data ready: docs={len(offs)} toks={len(toks)/1e6:.1f}M pretag={pretag_s:.1f}s "
        f"freqband=(freq={n_freq}, rare={n_rare}) retok={retok_stats}"
    )

    # 4. Metadata + Shared Unseen-Repo Holdout + Train Probe + Selection Plan
    if rank == 0:
        raw_meta, meta_s, meta_err = meta_scanner.join()
        if raw_meta is not None and len(doc_indices) != len(src_offs):
            res_full, repos_full, insts_full = raw_meta
            idx_np = np.asarray(doc_indices, dtype=np.int64)
            meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
        else:
            meta = raw_meta
        prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = DP.compute_prompt_hashes_and_shards(
            toks, offs, tagger, args.stratify_shards, args.seed + 1000
        )
        k_hold = min(args.holdout_docs, max(2, len(offs) // 10))
        holdout_docs = DP.pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
        holdout_set = set(int(d) for d in holdout_docs)
        p_inc, repo_ids, sel_stats = DP.compute_selection_plan(
            offs,
            meta,
            prompt_hashes,
            holdout_set,
            T=args.seq_len,
            one_win_per_sess=bool(args.one_win_per_sess),
            tier_a_frac=args.tier_a_frac,
            repo_alpha=args.repo_alpha,
            res0_rel=args.res0_rel,
            dup_rel=args.dup_rel,
        )
        train_candidates = [i for i in range(len(offs)) if i not in holdout_set and p_inc[i] > 0.0]
        rng_tp = np.random.default_rng(args.seed + 4242)
        k_tp = min(args.train_probe_docs, len(train_candidates))
        train_probe_docs = sorted(rng_tp.choice(train_candidates, size=k_tp, replace=False).tolist()) if k_tp > 0 else []
        plan_pkg = (sess_hashes, shard_of, eff_shards, holdout_docs, train_probe_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err)
    else:
        plan_pkg = None

    if use_ddp:
        obj = [plan_pkg]
        dist.broadcast_object_list(obj, src=0)
        plan_pkg = obj[0]
    sess_hashes, shard_of, eff_shards, holdout_docs, train_probe_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err = plan_pkg
    holdout_set = set(int(d) for d in holdout_docs)
    tok_byte_lens = np.asarray(ctok.pb_lens, dtype=np.float64)
    log(
        f"Plan ready: holdout_docs={len(holdout_docs)} train_probe_docs={len(train_probe_docs)} "
        f"meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}"
    )

    # 5. Build Member A & Member B configs
    cfg_a = dict(M.CONFIG)
    cfg_a.update(
        arch="inkling2",
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        hidden=int(args.a_hidden),
        inter=int(args.a_inter),
        layers=int(args.a_layers),
        loop_start=int(args.a_loop_start),
        loop_end=int(args.a_loop_end),
        loop_num_passes=int(args.a_loop_passes),
        heads=int(args.a_heads),
        kv_heads=int(args.a_kv_heads),
        head_dim=int(args.a_head_dim),
        qk_l2_clip_threshold=float(2.0 * math.sqrt(args.a_head_dim)),
        d_rel=int(args.a_d_rel),
        rel_extent=int(args.a_rel_extent),
        rel_l2_clip_threshold=float(2.0 * math.sqrt(args.a_d_rel)),
        sliding_window_size=int(args.a_window),
        loop_gate_rank=int(args.a_loop_gate_rank),
        use_ve=bool(args.a_use_ve),
        use_smear=bool(args.a_use_smear),
        seq_len=int(args.seq_len),
        checkpoint_loop=bool(args.a_checkpoint_loop),
        checkpoint_all=bool(args.a_checkpoint_all),
    )

    cfg_b = dict(M.QWEN_KV_CONFIG)
    cfg_b.update(
        arch="qwen3_kvsconv",
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        hidden=int(args.b_hidden),
        inter=int(args.b_inter),
        layers=int(args.b_layers),
        heads=int(args.b_heads),
        kv_heads=int(args.b_kv_heads),
        head_dim=int(args.b_head_dim),
        sliding_window_size=int(args.b_window),
        global_every=int(args.b_global_every),
        rope_theta=float(args.b_rope_theta),
        sconv_kernel_size=int(args.b_sconv_kernel),
        use_v_res=bool(args.b_use_v_res),
        use_attn_gate=bool(args.b_use_attn_gate),
        use_smear=bool(args.b_use_smear),
        seq_len=int(args.seq_len),
        checkpoint_layers=bool(args.b_checkpoint_all),
        checkpoint_all=bool(args.b_checkpoint_all),
    )

    # Step-0 Member B CUDA preflight (KNOWN_FAILURES #7: verifies VRAM & auto-enables ckpt if >62GB)
    if args.member in ("B", "both") and args.preflight_b and use_cuda and (not smoke_mode):
        eff_B = max(world, int(args.batch))
        run_member_b_preflight(cfg_b, eff_B // world, args.seq_len, args.ce_chunk, device, log, world=world)
        if use_ddp:
            dist.barrier()

    # 6. Allocate exact wall-clock deadlines for Member A and Member B
    now_train = time.perf_counter()
    rem_train_s = max(10.0, train_all_deadline - now_train)
    temp_grid = [round(0.80 + 0.025 * i, 4) for i in range(17)]  # [0.80, 0.825, ..., 1.20]
    w_grid = [round(0.05 * i, 4) for i in range(21)]              # [0.00, 0.05, ..., 1.00]

    shared_kw = dict(
        hard_exit_deadline=hard_exit_deadline,
        args=args,
        ctok=ctok,
        tagger=tagger,
        toks=toks,
        cats_mmap=cats_mmap,
        offs=offs,
        tok_byte_lens=tok_byte_lens,
        embed_wd_vec=embed_wd_vec,
        holdout_docs=holdout_docs,
        holdout_set=holdout_set,
        train_probe_docs=train_probe_docs,
        p_inc=p_inc,
        repo_ids=repo_ids,
        sess_hashes=sess_hashes,
        shard_of=shard_of,
        eff_shards=eff_shards,
        w_tc_shell=w_tc_shell,
        w_reply=w_reply,
        anneal_min=anneal_min,
        temp_grid=temp_grid,
        device=device,
        rank=rank,
        world=world,
        use_ddp=use_ddp,
        use_cuda=use_cuda,
        smoke_mode=smoke_mode,
        t0=t0,
        log=log,
    )

    sum_a = sum_b = None
    lp_a = lp_b = bytes_a = bytes_b = None

    if args.member in ("A", "both"):
        budget_a = rem_train_s * (args.time_frac_a if args.member == "both" else 1.0)
        swa_res_a = min(args.member_swa_reserve_s, 0.15 * budget_a)
        deadline_a = time.perf_counter() + budget_a
        log(f"Launching Member A (Inkling-2-D1280-VESmear): budget={budget_a:.1f}s swa_reserve={swa_res_a:.1f}s")
        sum_a, lp_a, bytes_a = train_one_member(
            member_tag="A_inkling",
            member_file="member_0.pt",
            cfg=cfg_a,
            muon_lr=args.a_muon_lr,
            adam_lr=args.a_adam_lr,
            member_seed=args.seed,
            member_deadline=deadline_a,
            swa_reserve_s=swa_res_a,
            **shared_kw,
        )
        # Immediately write a valid fallback manifest so out_dir/model.pt is ALWAYS valid
        if rank == 0:
            fallback_manifest = {
                "member_files": ["member_0.pt"],
                "weights": [1.0],
                "temps": [float(sum_a["solo_T"])],
                "seq_len": int(args.seq_len),
                "eos_id": int(ctok.eos_id),
            }
            torch.save(fallback_manifest, os.path.join(args.out, "model.pt"))

    if args.member in ("B", "both"):
        budget_b = max(10.0, train_all_deadline - time.perf_counter())
        swa_res_b = min(args.member_swa_reserve_s, 0.15 * budget_b)
        deadline_b = time.perf_counter() + budget_b
        m_file_b = "member_1.pt" if args.member == "both" else "member_0.pt"
        log(f"Launching Member B (DeepQwen3KVsconv-D1280): budget={budget_b:.1f}s swa_reserve={swa_res_b:.1f}s")
        sum_b, lp_b, bytes_b = train_one_member(
            member_tag="B_qwenkv",
            member_file=m_file_b,
            cfg=cfg_b,
            muon_lr=args.b_muon_lr,
            adam_lr=args.b_adam_lr,
            member_seed=args.seed + 101,
            member_deadline=deadline_b,
            swa_reserve_s=swa_res_b,
            **shared_kw,
        )

    # 7. Exact DDP probability-space K=2 calibration (or solo manifest)
    calib_info = None
    if args.member == "both":
        t_cal0 = time.perf_counter()
        calib_info = calibrate_k2_ensemble(lp_a, lp_b, bytes_a, temp_grid, w_grid, device, world)
        log(
            f"K=2 EXACT CALIBRATION ({time.perf_counter() - t_cal0:.2f}s) | "
            f"w=({calib_info['best_w_a']:.2f}, {calib_info['best_w_b']:.2f}) "
            f"T=({calib_info['best_T_a']:.3f}, {calib_info['best_T_b']:.3f}) | "
            f"ens_bpb={calib_info['best_ens_bpb']:.5f} vs solo_A={calib_info['solo_a_bpb']:.5f} "
            f"solo_B={calib_info['solo_b_bpb']:.5f} eq50_raw={calib_info['eq50_raw_bpb']:.5f} "
            f"gain={calib_info['ens_gain_vs_best_solo']:+.5f}"
        )

    # Synchronize all ranks, then destroy process group BEFORE rank-0-only save & cleanup (KNOWN_FAILURES #2 & #6)
    if use_cuda:
        torch.cuda.synchronize(device)
    if use_ddp:
        dist.barrier()
        dist.destroy_process_group()

    if rank == 0:
        if args.member == "both":
            wa = float(calib_info["best_w_a"])
            wb = float(calib_info["best_w_b"])
            if wa >= 0.98:
                manifest = {
                    "member_files": ["member_0.pt"],
                    "weights": [1.0],
                    "temps": [float(calib_info["solo_a_T"])],
                    "seq_len": int(args.seq_len),
                    "eos_id": int(ctok.eos_id),
                }
                final_bpb = float(calib_info["solo_a_bpb"])
            elif wb >= 0.98:
                manifest = {
                    "member_files": ["member_1.pt"],
                    "weights": [1.0],
                    "temps": [float(calib_info["solo_b_T"])],
                    "seq_len": int(args.seq_len),
                    "eos_id": int(ctok.eos_id),
                }
                final_bpb = float(calib_info["solo_b_bpb"])
            else:
                manifest = {
                    "member_files": ["member_0.pt", "member_1.pt"],
                    "weights": [wa, wb],
                    "temps": [float(calib_info["best_T_a"]), float(calib_info["best_T_b"])],
                    "seq_len": int(args.seq_len),
                    "eos_id": int(ctok.eos_id),
                }
                final_bpb = float(calib_info["best_ens_bpb"])
        elif args.member == "A":
            manifest = {
                "member_files": ["member_0.pt"],
                "weights": [1.0],
                "temps": [float(sum_a["solo_T"])],
                "seq_len": int(args.seq_len),
                "eos_id": int(ctok.eos_id),
            }
            final_bpb = float(sum_a["solo_cal_args_bpb"])
        else:
            manifest = {
                "member_files": ["member_0.pt"],
                "weights": [1.0],
                "temps": [float(sum_b["solo_T"])],
                "seq_len": int(args.seq_len),
                "eos_id": int(ctok.eos_id),
            }
            final_bpb = float(sum_b["solo_cal_args_bpb"])

        ckpt_path = os.path.join(args.out, "model.pt")
        torch.save(manifest, ckpt_path)
        summary = {
            "campaign": "sr-68/exp04-k2-inkling-qwenkv-pure-6h",
            "member_mode": args.member,
            "wall_s": round(time.perf_counter() - t0, 2),
            "manifest": manifest,
            "final_holdout_args_bpb": round(final_bpb, 6),
            "member_a": sum_a,
            "member_b": sum_b,
            "k2_calibration": calib_info,
        }
        with open(os.path.join(args.out, "train_summary.json"), "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2)
        log(
            f"DONE! Saved manifest {ckpt_path} ({manifest['member_files']} w={manifest['weights']} "
            f"T={manifest['temps']}) | final_holdout_args_bpb={final_bpb:.5f} | total_wall={summary['wall_s']}s"
        )

        # Clean up temporary retokenization mmap directory
        if retok_tmp_dir and os.path.isdir(retok_tmp_dir):
            try:
                shutil.rmtree(retok_tmp_dir, ignore_errors=True)
            except Exception:
                pass


if __name__ == "__main__":
    main()
