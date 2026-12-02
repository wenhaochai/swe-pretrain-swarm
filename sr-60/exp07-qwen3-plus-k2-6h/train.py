"""[C][60m/unlimited] Pure-Static `Qwen3-Plus` Trainer — Fast SM90 FA3 Merge of Group A + B + D Winners.

Merges:
  - Group A (Controlled Full-Step Winners on Qwen3):
      * Native SM90 FlashAttention-3 varlen `3:1` SWA-2048 : Full-32K (`20L x 1024D, I=3072, H=16, KV=4, hd=64`,
        ~240M active / ~400M total with untied value embeddings; 0 extra attention FLOPs).
      * Per-head QK-Norm + Hybrid Pre/Post RMSNorm + RoPE (theta=500k) + 0.5x `o_proj`/`down_proj` init (#0fa99d2).
      * Doc-isolated 4-tap Causal K/V ShortConv (Inkling-2 #1 knockout win: -0.0100 Dev BPB, -4.8 SE).
      * Untied Gated Token Value Embeddings on layers 1..L-1 (`2*sigmoid(gate)`, -0.0080 Dev BPB, -3.8 SE).
      * Asymmetric Sigmoid Logit Softcap `23 * sigmoid((u + 5) / 7.5)` (-0.0061 Dev BPB, -2.9 SE) with exact
        analytic chain-rule gradient fused inside `InPlaceChunkedCE`.
      * Training-only compile-away BiMorph (`SurfaceEmbedding` + `SpellingHead` tying, folded pre-SWA/export).
  - Group B (Verified Multi-Epoch Anti-Memorization & Loss):
      * `a4` cooldown-annealed context-token loss (`1.0 -> 0.15` over `[0.60, 1.00]`, -0.0170 BPB).
      * Keep `emb_drop` active through cooldown (`--emb_drop_anneal 0`, `sr-25` -0.0084 BPB 2-seed).
      * Two-Phase Diversity-to-Resolved WSD + Copy-Aware Smooth Convex Loss Floor (`sr-41`, annealed to 0).
      * Power-1.5 D2Z schedule (`sr-28`), Cooldown `beta2` (`0.98->0.99`), matched seen/unseen `res1` probe,
        Dual-Window Frobenius-Sphere Hyperball SWA + post-softcap `head_tau` calibration on unseen `val_res1`.
  - Group D (Kernels & Infra):
      * Pre-CUDA 64-worker forked FastSetup (`sr-30`) + bug-fixed `AsyncMetadataScanner` (`260s` timeout).
      * Constant `N_per_gpu = 32,768` across `4x8192 -> 2x16384 -> 1x32768` -> ZERO `torch.compile` recompiles.
      * CPU-stashed `init_sd` compile warmup (zero N2 VRAM OOM).
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/qwen3plus_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import json
import math
import sys
import time
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import data_infra as DI
import extra_stream as ES
import lexical as LEX
import model as M

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    # Time budget (6h K=2 flagship: 21150s leaves 450s inside 21600s for save + 2-member pure-static FA3 scoring)
    ap.add_argument("--total_wall_s", type=float, default=21150.0)
    ap.add_argument("--reserve_end_s", type=float, default=120.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--num_models", type=int, default=2)
    # Optional heterogeneous Member-1 architecture (Wide-18L 1280D I=2816 H=20 KV=4 global_every=3, 391.3M)
    ap.add_argument("--m1_layers", type=int, default=18)
    ap.add_argument("--m1_hidden", type=int, default=1280)
    ap.add_argument("--m1_inter", type=int, default=2816)
    ap.add_argument("--m1_heads", type=int, default=20)
    ap.add_argument("--m1_kv_heads", type=int, default=4)
    ap.add_argument("--m1_global_every", type=int, default=3)
    # Tokenizer & corpus
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--fit_docs", type=int, default=2200)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--work_match_block", type=int, default=128)
    # Architecture (`Qwen3-Plus-24L`: 24L x 1024D, I=2560, H=16, KV=4, hd=64, 5 shared VE tables)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=2560)
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_theta", type=float, default=500000.0)
    ap.add_argument("--sliding_window", type=int, default=2048)
    ap.add_argument("--global_every", type=int, default=4)
    ap.add_argument("--use_kv_sconv", type=int, default=1)
    ap.add_argument("--sconv_init_std", type=float, default=0.02)
    ap.add_argument("--use_value_embeds", type=int, default=1)
    ap.add_argument("--num_ve_tables", type=int, default=5)
    ap.add_argument("--ve_gate_dim", type=int, default=32)
    ap.add_argument("--ve_gate_init_bias", type=float, default=-2.2)
    ap.add_argument("--use_logit_softcap", type=int, default=1)
    ap.add_argument("--softcap_scale", type=float, default=23.0)
    ap.add_argument("--softcap_shift", type=float, default=5.0)
    ap.add_argument("--softcap_div", type=float, default=7.5)
    ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_surface_head", type=int, default=1)
    # Constant N_per_gpu = 32,768 curriculum: 4x8192 -> 2x16384 -> 1x32768
    ap.add_argument("--tokens_per_gpu", type=int, default=32768)
    ap.add_argument("--stage1_t", type=int, default=8192)
    ap.add_argument("--stage2_t", type=int, default=16384)
    ap.add_argument("--stage3_t", type=int, default=32768)
    ap.add_argument("--stage2_frac", type=float, default=0.52)
    ap.add_argument("--stage3_frac", type=float, default=0.72)
    ap.add_argument("--ce_chunk", type=int, default=2048)
    ap.add_argument("--use_smem_ce", type=int, default=1)
    # Optimizer & schedule (MuonH + AdamH + AdamW, Power-1.5 D2Z, Cooldown beta2)
    ap.add_argument("--lr_muon", type=float, default=0.012)
    ap.add_argument("--lr_adam", type=float, default=0.0040)
    ap.add_argument("--lr_ve_scale", type=float, default=1.0)
    ap.add_argument("--wd_emb", type=float, default=0.0)
    ap.add_argument("--wd_ve", type=float, default=0.01)
    ap.add_argument("--warmup_frac", type=float, default=0.03)
    ap.add_argument("--cooldown_frac", type=float, default=0.28)
    ap.add_argument("--min_lr_frac", type=float, default=0.01)
    ap.add_argument("--cooldown_power", type=float, default=1.5)
    ap.add_argument("--beta2_base", type=float, default=0.98)
    ap.add_argument("--beta2_cool", type=float, default=0.99)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--head_row_eq", type=float, default=0.15)  # RowEq-AdamH (sr-26/exp04 auto/213 #1 pure-static 0.15143)
    # Group B anti-memorization
    ap.add_argument("--p1_tier_a", type=float, default=0.85)
    ap.add_argument("--p1_res0_rel", type=float, default=0.55)
    ap.add_argument("--p1_dup_rel", type=float, default=0.45)
    ap.add_argument("--p1_max_wins", type=int, default=3)
    ap.add_argument("--p2_tier_a", type=float, default=0.75)
    ap.add_argument("--p2_res0_rel", type=float, default=0.16)
    ap.add_argument("--p2_dup_rel", type=float, default=0.22)
    ap.add_argument("--p2_max_wins", type=int, default=1)
    ap.add_argument("--repo_alpha", type=float, default=0.35)
    ap.add_argument("--emb_drop", type=float, default=0.04)
    ap.add_argument("--mlp_drop", type=float, default=0.04)
    ap.add_argument("--head_drop", type=float, default=0.04)
    ap.add_argument("--drop_anneal_start", type=float, default=0.72)
    ap.add_argument("--emb_drop_anneal", type=int, default=0)
    ap.add_argument("--neftune_eta", type=float, default=0.06)
    ap.add_argument("--neftune_anneal_start", type=float, default=0.55)
    ap.add_argument("--neftune_anneal_end", type=float, default=0.72)
    ap.add_argument("--w_ctx_min", type=float, default=0.15)
    # Optional Copy-Aware Smooth Convex Loss Floor (0.0 -> fast 396-CTA SM90 SMEM Softcap CE)
    ap.add_argument("--loss_floor_s", type=float, default=0.0)
    ap.add_argument("--tau_synth", type=float, default=0.08)
    ap.add_argument("--tau_ctx", type=float, default=0.12)
    ap.add_argument("--floor_anneal_start", type=float, default=0.72)
    ap.add_argument("--floor_anneal_end", type=float, default=0.90)
    ap.add_argument("--k_val_probe", type=int, default=32)
    ap.add_argument("--k_train_probe", type=int, default=32)
    ap.add_argument("--probe_max_wins", type=int, default=0)
    ap.add_argument("--swa_start_frac", type=float, default=0.70)
    ap.add_argument("--swa_short_frac", type=float, default=0.88)
    ap.add_argument("--swa_max_snaps", type=int, default=80)
    # Auto-curated zero-stall `/data/train/extra/` curriculum (6h K=2 flagship: 55% Tier-0 + 25% Tier-1 -> pure in-domain @84%)
    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_p_t0", type=float, default=0.55)
    ap.add_argument("--extra_p_t1", type=float, default=0.25)
    ap.add_argument("--extra_mid_start", type=float, default=0.72)
    ap.add_argument("--extra_cool_start", type=float, default=0.84)
    ap.add_argument("--extra_t0_r2_keep", type=float, default=0.60)
    ap.add_argument("--extra_t1_r2_keep", type=float, default=0.35)
    ap.add_argument("--extra_t0_res0_prob", type=float, default=0.35)
    ap.add_argument("--extra_t0_unk_prob", type=float, default=0.35)
    ap.add_argument("--extra_soften_reg", type=int, default=1)
    ap.add_argument("--extra_role_gate", type=int, default=1)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


# --------------------------------------------------------------------------------------------- In-Place ChunkedCE + Analytic Softcap + LossFloor
class InPlaceChunkedCE(torch.autograd.Function):
    """Memory-optimal exact weighted CE with fused Asymmetric Sigmoid Logit Softcap & Copy-Aware Convex LossFloor.

    When `use_softcap=True`:
      u      = h @ W^T
      sig    = sigmoid((u + shift) / div)
      logits = scale * sig
      d(logits)/du = (scale / div) * sig * (1 - sig)
      dL/du  = (eff_w / sum_w) * (softmax(logits) - e_y) * (scale / div) * sig * (1 - sig)
    """

    @staticmethod
    def forward(
        ctx,
        h,
        W32,
        tgt,
        w,
        tau_tok,
        floor_s: float,
        args_mask,
        chunk: int,
        gW_out: torch.Tensor,
        args_stats_out: torch.Tensor,
        head_surface_rows=None,
        use_softcap: bool = True,
        sc_scale: float = 23.0,
        sc_shift: float = 5.0,
        sc_div: float = 7.5,
    ):
        N, D = h.shape
        dev = h.device
        W_eff = LEX.fold_surface_weight(W32, head_surface_rows) if head_surface_rows is not None else W32
        W = W_eff.to(torch.bfloat16)
        h_bf = h.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        gW_out.zero_()
        gh = torch.empty((N, D), dtype=torch.bfloat16, device=dev)
        loss_sum = torch.zeros((), dtype=torch.float32, device=dev)
        args_sum = torch.zeros((), dtype=torch.float32, device=dev)
        args_cnt = torch.zeros((), dtype=torch.float32, device=dev)
        row_idx = torch.arange(min(N, int(chunk)), dtype=torch.long, device=dev)
        use_floor = (tau_tok is not None) and (float(floor_s) > 0.0)
        inv_s = (1.0 / float(floor_s)) if use_floor else 0.0
        inv_div = 1.0 / float(sc_div)
        sc_slope = float(sc_scale) * inv_div

        for i in range(0, N, int(chunk)):
            j = min(N, i + int(chunk))
            m = j - i
            h_i = h_bf[i:j]
            tgt_i = tgt[i:j]
            w_i = w[i:j]
            u = (h_i @ W.t()).float()
            if use_softcap:
                sig = torch.sigmoid((u + float(sc_shift)) * inv_div)
                logits = float(sc_scale) * sig
            else:
                sig = None
                logits = u
            lse = torch.logsumexp(logits, dim=-1)
            tl = logits.gather(1, tgt_i[:, None]).squeeze(1)
            nll = lse - tl
            if args_mask is not None:
                am_i = args_mask[i:j]
                args_sum = args_sum + (nll * am_i).sum()
                args_cnt = args_cnt + am_i.sum()
            if use_floor:
                tau_i = tau_tok[i:j]
                has_tau = tau_i > 0.0
                fl_loss = float(floor_s) * F.softplus((nll - tau_i) * inv_s)
                eff_nll = torch.where(has_tau, fl_loss, nll)
                fl_grad = torch.where(has_tau, torch.sigmoid((nll - tau_i) * inv_s), torch.ones_like(nll))
                loss_sum = loss_sum + (eff_nll * w_i).sum()
                eff_w = w_i * fl_grad
            else:
                loss_sum = loss_sum + (nll * w_i).sum()
                eff_w = w_i
            p = torch.exp(logits - lse[:, None])
            p[row_idx[:m], tgt_i] -= 1.0
            if use_softcap:
                p.mul_(sc_slope * sig * (1.0 - sig))
            g_i = (p * (eff_w * inv_n)[:, None]).to(torch.bfloat16)
            gW_out.add_((g_i.t() @ h_i).float())
            gh[i:j].copy_(g_i @ W)

        if head_surface_rows is not None:
            LEX.scatter_surface_grad_(gW_out, head_surface_rows)
        if args_stats_out is not None:
            args_stats_out[0] = args_sum
            args_stats_out[1] = args_cnt
        ctx.save_for_backward(gh)
        return loss_sum * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return (gh * go.to(gh.dtype),) + (None,) * 14


# --------------------------------------------------------------------------------------------- MuonH + AdamH + AdamW
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-5) -> torch.Tensor:
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: float) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def clip_(grads: list, max_norm: float):
    valid = [g for g in grads if g is not None]
    if not valid:
        return torch.zeros(())
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(valid)))
    scale = torch.clamp(max_norm / norm.clamp(min=1e-12), max=1.0)
    torch._foreach_mul_(valid, scale)
    return norm


def _adamh(
    W, g, mu, nu, lr, b1: float, b2, bc1, bc2, eps: float,
    row_eq_scale: float = 0.0, r0_priv: float = 1.0, s_eq: int = 0,
):
    mu.lerp_(g, 1.0 - b1)
    nu.lerp_(g * g, 1.0 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    if row_eq_scale > 0.0 and s_eq > 0:
        # RowEq-AdamH (sr-26/exp04 auto/213): radial restoring term on private lm_head slice before Frobenius retraction
        w_priv = W[:, :s_eq]
        r_row = w_priv.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        u[:, :s_eq].add_(w_priv * (row_eq_scale * (1.0 - (r0_priv / r_row))))
    W.copy_(norm_preserving(W[None], u[None], lr)[0])


_adamh_c = _adamh


class Qwen3MuonH:
    """Frobenius-sphere MuonH (dense attn/MLP projections) + RowEq-AdamH (lm_head) + AdamW (embed/ve/sconv/gates/norms)."""

    def __init__(
        self,
        model: M.Qwen3Plus,
        wd_emb: float = 0.0,
        wd_ve: float = 0.01,
        lr_ve_scale: float = 1.0,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        head_row_eq: float = 0.15,
    ):
        self.m, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        self.wd_emb = float(wd_emb)
        self.wd_ve = float(wd_ve)
        self.lr_ve_scale = float(lr_ve_scale)
        self.head_row_eq = max(0.0, float(head_row_eq))

        self.muon = []
        for blk in model.layers:
            for lin in (blk.q_proj, blk.k_proj, blk.v_proj, blk.o_proj, blk.gate_proj, blk.up_proj, blk.down_proj):
                self.muon.append(lin.weight)
        assert len(self.muon) == 7 * len(model.layers)
        ve_params = [tbl.weight for tbl in model.ve_embeds] if model.ve_embeds is not None else []

        self.buf = [torch.zeros_like(p) for p in self.muon]
        self.groups = {}
        for i, p in enumerate(self.muon):
            self.groups.setdefault(tuple(sorted(p.shape)), []).append(i)

        self.head = model.lm_head.weight
        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        V, D = self.head.shape
        self.head_priv_dim = (D // 2) if (getattr(model, "head_surface_rows", None) is not None) else D
        self.head_r0_priv = max(
            1e-8,
            float(self.head.detach()[:, :self.head_priv_dim].float().norm().item()) / math.sqrt(max(1, V)),
        )
        self.head_row_eq_scale = (
            self.head_row_eq * math.sqrt(float(max(1, self.head_priv_dim))) / self.head_r0_priv
            if self.head_row_eq > 0.0
            else 0.0
        )
        self.t = 0
        self.b2_prod = 1.0

        emb_params = [model.embed.weight]
        muon_ids = {id(p) for p in self.muon}
        ve_ids = {id(p) for p in ve_params}
        emb_ids = {id(p) for p in emb_params}
        head_id = id(self.head)
        other_params = [
            p for p in model.parameters()
            if id(p) not in muon_ids and id(p) != head_id and id(p) not in emb_ids and id(p) not in ve_ids
        ]
        self.adam_params = emb_params + ve_params + other_params
        assert sum(p.numel() for p in self.muon + [self.head] + self.adam_params) == sum(p.numel() for p in model.parameters())

        # Exact set of parameter names living on the Frobenius sphere (used by Hyperball SWA)
        sphere_ids = muon_ids | {head_id}
        self.sphere_keys = {name for name, p in model.named_parameters() if id(p) in sphere_ids}

        param_groups = [
            {"params": emb_params, "weight_decay": self.wd_emb, "lr_mult": 1.0},
            {"params": other_params, "weight_decay": 0.0, "lr_mult": 1.0},
        ]
        if ve_params:
            param_groups.append({"params": ve_params, "weight_decay": self.wd_ve, "lr_mult": self.lr_ve_scale})
        self.adam = torch.optim.AdamW(
            param_groups, lr=0.0, betas=(beta1, beta2), eps=max(eps, 1e-12),
            fused=model.embed.weight.is_cuda,
        )

    @torch.no_grad()
    def step(self, lr: float, adam_lr: float, b2_cur: float = None, wait=lambda group: None):
        self.t += 1
        b2_use = self.b2 if b2_cur is None else float(b2_cur)
        self.b2_prod *= b2_use
        stats = {}

        wait("muon")
        g = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.muon]
        stats["gnorm_muon"] = float(clip_(g, self.mgn).item())
        torch._foreach_mul_(self.buf, self.m)
        torch._foreach_add_(self.buf, g)
        upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))
        for _, idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            newP = norm_preserving(P, newton_schulz(U), lr)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)

        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = float(clip_([gh], self.mgn).item())
        dev = gh.device
        _adamh_c(
            self.head, gh, self.h_mu, self.h_nu,
            torch.tensor(lr, device=dev, dtype=torch.float32),
            self.b1,
            torch.tensor(b2_use, device=dev, dtype=torch.float32),
            torch.tensor(1.0 - self.b1 ** self.t, device=dev, dtype=torch.float32),
            torch.tensor(max(1e-6, 1.0 - self.b2_prod), device=dev, dtype=torch.float32),
            self.eps,
            self.head_row_eq_scale,
            self.head_r0_priv,
            self.head_priv_dim,
        )

        wait("adam")
        stats["gnorm_adam"] = float(clip_([p.grad for p in self.adam_params if p.grad is not None], self.mgn).item())
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr * grp["lr_mult"]
            grp["betas"] = (self.b1, b2_use)
        self.adam.step()
        return stats


# --------------------------------------------------------------------------------------------- Schedule, Role Weights & LossFloor LUT
def wsd_power_lr_factor(
    frac: float,
    warmup_frac: float,
    cooldown_frac: float,
    min_lr_frac: float = 0.01,
    power: float = 1.5,
) -> float:
    f = float(max(0.0, min(1.0, frac)))
    if warmup_frac > 0.0 and f < warmup_frac:
        return max(0.05, f / warmup_frac)
    cd_start = max(warmup_frac, 1.0 - cooldown_frac)
    if f < cd_start:
        return 1.0
    rem = max(1e-6, 1.0 - cd_start)
    p = min(1.0, (f - cd_start) / rem)
    return float(min_lr_frac) + (1.0 - float(min_lr_frac)) * ((1.0 - p) ** float(power))


def build_role_weight_lut(frac: float, w_ctx_min: float, device: torch.device, extra_role_gate: bool = True) -> torch.Tensor:
    """Cooldown-annealed context-token loss (`sr-69 a4` 1.0->0.15 over [0.60, 1.00]) + zero-overhead ExtraRoleGate (cats 10..19)."""
    a = 1.0 if frac < 0.60 else max(float(w_ctx_min), 1.0 - (1.0 - float(w_ctx_min)) * ((frac - 0.60) / 0.40))
    base = [
        0.33 * a,   # 0: tool_dead
        0.05 * a,   # 1: sys
        0.45 * a,   # 2: user
        0.48 * a,   # 3: think_dead
        0.50 * a,   # 4: reply
        0.55,       # 5: tc_shell
        1.24,       # 6: args_synth
        0.96,       # 7: args_copy
        0.45 * a,   # 8: copy_src
        0.42,       # 9: orphan mid-session damped args_copy
    ]
    if extra_role_gate:
        # Concentrate extra/ gradient onto execution-verified <tool_args> + copy_src while damping foreign <sys>/<think>/tc_shell
        ext = [
            0.33 * a * 0.30,  # 10: extra tool_resp
            0.0,              # 11: extra foreign <system>
            0.45 * a * 0.30,  # 12: extra user
            0.48 * a * 0.20,  # 13: extra foreign <think>
            0.50 * a * 0.20,  # 14: extra foreign <reply>
            0.55 * 0.20,      # 15: extra foreign tc_shell
            1.24 * 1.25,      # 16: extra grounded args_synth
            0.96 * 1.25,      # 17: extra grounded args_copy
            0.45 * a * 1.25,  # 18: extra hindsight copy_src
            0.42 * 1.25,      # 19: extra orphan args_copy
        ]
    else:
        ext = list(base)
    return torch.tensor(base + ext, dtype=torch.float32, device=device)


def build_loss_floor_lut(
    frac: float,
    tau_synth: float,
    tau_ctx: float,
    anneal_start: float,
    anneal_end: float,
    device: torch.device,
):
    if frac >= anneal_end or (tau_synth <= 0.0 and tau_ctx <= 0.0):
        return None
    if frac <= anneal_start:
        scale = 1.0
    else:
        scale = max(0.0, 1.0 - (frac - anneal_start) / max(1e-6, anneal_end - anneal_start))
    ts = float(tau_synth) * scale
    tc = float(tau_ctx) * scale
    lut = [tc, tc, tc, tc, tc, tc, ts, 0.0, tc, 0.0]
    return torch.tensor(lut + lut, dtype=torch.float32, device=device)


# --------------------------------------------------------------------------------------------- Memorization-Gap Probe & Calibration
_PROBE_CACHE = {}


def _get_probe_doc(d_idx: int, ctok: M.CopyTikTok, toks: np.ndarray, offs: np.ndarray):
    if d_idx in _PROBE_CACHE:
        return _PROBE_CACHE[d_idx]
    slo, shi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
    arr = np.asarray(toks[slo:shi], dtype=np.int64)
    if len(arr) < 4:
        _PROBE_CACHE[d_idx] = None
        return None
    eos_id = int(ctok.eos_id)
    lo_s = 1 if arr[0] == int(ctok.bos_id) else 0
    hi_s = len(arr) - 1 if arr[-1] == eos_id else len(arr)
    if hi_s <= lo_s + 2:
        _PROBE_CACHE[d_idx] = None
        return None
    ids_list = arr[lo_s:hi_s].tolist()
    text = ctok.decode(ids_list)
    t_offs = ctok.token_offsets(text)
    if len(t_offs) != len(ids_list):
        _PROBE_CACHE[d_idx] = None
        return None
    asst_spans = assistant_spans(text)
    tc_spans = tool_call_spans(text, asst_spans)
    arg_spans = tool_args_spans(text, tc_spans)
    if not arg_spans:
        _PROBE_CACHE[d_idx] = None
        return None
    arg_bytes = span_bytes(text, arg_spans)
    if arg_bytes <= 0:
        _PROBE_CACHE[d_idx] = None
        return None
    a_mask = model_output_mask(text, np.asarray(t_offs, dtype=np.int64), arg_spans)
    if not np.any(a_mask):
        _PROBE_CACHE[d_idx] = None
        return None
    entry = (ids_list, a_mask, float(arg_bytes))
    _PROBE_CACHE[d_idx] = entry
    return entry


@torch.no_grad()
def eval_probe_bpb(
    model: M.Qwen3Plus,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    offs: np.ndarray,
    doc_indices: list,
    seq_len: int,
    rank: int,
    world: int,
    device: torch.device,
    max_wins_per_doc: int = 0,
    collect_target_logprobs: bool = False,
):
    """Exact official-metric `dev_bpb_tool_args` (strided L, S=L//2) on train-only probe docs."""
    if not doc_indices:
        return (float("nan"), None, 0.0) if collect_target_logprobs else float("nan")
    was_train = model.training
    model.eval()
    ln2 = math.log(2.0)
    eos_id = int(ctok.eos_id)
    S = max(1, int(seq_len) // 2)
    W_head = (
        LEX.fold_surface_weight(model.lm_head.weight, model.head_surface_rows)
        if model.head_surface_rows is not None
        else model.lm_head.weight
    )
    W_bf = W_head.to(torch.bfloat16)
    use_sc = bool(model.c.get("use_logit_softcap", True))
    sc_scale = float(model.c.get("softcap_scale", 23.0))
    sc_shift = float(model.c.get("softcap_shift", 5.0))
    sc_div = float(model.c.get("softcap_div", 7.5))
    inv_tau = 1.0 / max(1e-4, float(model.c.get("head_tau", 1.0)))

    tot_bits = torch.zeros((), dtype=torch.float64, device=device)
    tot_bytes = torch.zeros((), dtype=torch.float64, device=device)
    lps_chunks = [] if collect_target_logprobs else None

    for idx_pos in range(rank, len(doc_indices), world):
        d_idx = int(doc_indices[idx_pos])
        entry = _get_probe_doc(d_idx, ctok, toks, offs)
        if entry is None:
            continue
        ids_list, a_mask, arg_bytes = entry
        tot_bytes += arg_bytes

        n_tok = len(ids_list)
        lo, prev, n_win = 0, 0, 0
        while lo < n_tok:
            hi = min(lo + int(seq_len), n_tok)
            sf = max(1, prev - lo)
            if hi - lo > sf and bool(np.any(a_mask[lo + sf:hi])):
                t_ids = torch.tensor(ids_list[lo:hi], dtype=torch.long, device=device)
                cu = M.doc_boundaries(t_ids.unsqueeze(0), eos_id)
                h = model.hidden(t_ids, cu)
                sel = torch.from_numpy(a_mask[lo + sf:hi]).to(device=device, dtype=torch.bool)
                pos_idx = torch.nonzero(sel, as_tuple=False).squeeze(-1)
                if pos_idx.numel() > 0:
                    h_sel = h[sf - 1 + pos_idx]
                    tgt_sel = t_ids[sf + pos_idx]
                    for ci in range(0, h_sel.shape[0], 2048):
                        lg = (h_sel[ci:ci + 2048] @ W_bf.t()).float()
                        if use_sc:
                            lg = M.apply_logit_softcap(lg, sc_scale, sc_shift, sc_div)
                        if inv_tau != 1.0:
                            lg = lg * inv_tau
                        lse = torch.logsumexp(lg, dim=-1)
                        tl = lg.gather(1, tgt_sel[ci:ci + 2048, None]).squeeze(1)
                        lp = tl - lse
                        tot_bits += (-lp.sum() / ln2).double()
                        if collect_target_logprobs:
                            lps_chunks.append(lp.cpu())
                n_win += 1
                if max_wins_per_doc > 0 and n_win >= max_wins_per_doc:
                    break
            if hi >= n_tok:
                break
            prev = hi
            lo += S

    if world > 1:
        dist.all_reduce(tot_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()
    b_val = float(tot_bytes.item())
    bpb = float(tot_bits.item()) / b_val if b_val > 0.0 else float("nan")
    if collect_target_logprobs:
        lps = torch.cat(lps_chunks, dim=0) if lps_chunks else torch.zeros(0, dtype=torch.float32)
        return bpb, lps, b_val
    return bpb


@torch.no_grad()
def calibrate_head_tau(
    model: M.Qwen3Plus,
    ctok: M.CopyTikTok,
    toks: np.ndarray,
    offs: np.ndarray,
    doc_indices: list,
    seq_len: int,
    rank: int,
    world: int,
    device: torch.device,
    max_wins_per_doc: int = 0,
    tau_grid: tuple = (0.94, 0.96, 0.98, 1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15, 1.18),
    min_gain: float = 5e-5,
):
    """1-pass exact unseen-repo calibration of post-softcap scalar temperature `head_tau`."""
    if not doc_indices:
        return 1.0, float("nan"), float("nan")
    was_train = model.training
    model.eval()
    ln2 = math.log(2.0)
    eos_id = int(ctok.eos_id)
    S = max(1, int(seq_len) // 2)
    W_bf = model.lm_head.weight.to(torch.bfloat16)
    use_sc = bool(model.c.get("use_logit_softcap", True))
    sc_scale = float(model.c.get("softcap_scale", 23.0))
    sc_shift = float(model.c.get("softcap_shift", 5.0))
    sc_div = float(model.c.get("softcap_div", 7.5))

    n_tau = len(tau_grid)
    inv_taus = [1.0 / float(t) for t in tau_grid]
    tot_bits = torch.zeros((n_tau,), dtype=torch.float64, device=device)
    tot_bytes = torch.zeros((), dtype=torch.float64, device=device)

    for idx_pos in range(rank, len(doc_indices), world):
        d_idx = int(doc_indices[idx_pos])
        entry = _get_probe_doc(d_idx, ctok, toks, offs)
        if entry is None:
            continue
        ids_list, a_mask, arg_bytes = entry
        tot_bytes += arg_bytes
        n_tok = len(ids_list)
        lo, prev, n_win = 0, 0, 0
        while lo < n_tok:
            hi = min(lo + int(seq_len), n_tok)
            sf = max(1, prev - lo)
            if hi - lo > sf and bool(np.any(a_mask[lo + sf:hi])):
                t_ids = torch.tensor(ids_list[lo:hi], dtype=torch.long, device=device)
                cu = M.doc_boundaries(t_ids.unsqueeze(0), eos_id)
                h = model.hidden(t_ids, cu)
                sel = torch.from_numpy(a_mask[lo + sf:hi]).to(device=device, dtype=torch.bool)
                pos_idx = torch.nonzero(sel, as_tuple=False).squeeze(-1)
                if pos_idx.numel() > 0:
                    h_sel = h[sf - 1 + pos_idx]
                    tgt_sel = t_ids[sf + pos_idx]
                    for ci in range(0, h_sel.shape[0], 2048):
                        lg = (h_sel[ci:ci + 2048] @ W_bf.t()).float()
                        if use_sc:
                            lg = M.apply_logit_softcap(lg, sc_scale, sc_shift, sc_div)
                        tg = tgt_sel[ci:ci + 2048]
                        tl = lg.gather(1, tg[:, None]).squeeze(1)
                        for ti, inv_t in enumerate(inv_taus):
                            lse_t = torch.logsumexp(lg * inv_t, dim=-1)
                            tot_bits[ti] += ((lse_t - tl * inv_t).sum() / ln2).double()
                n_win += 1
                if max_wins_per_doc > 0 and n_win >= max_wins_per_doc:
                    break
            if hi >= n_tok:
                break
            prev = hi
            lo += S

    if world > 1:
        dist.all_reduce(tot_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(tot_bytes, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()
    b_val = float(tot_bytes.item())
    if b_val <= 0.0:
        return 1.0, float("nan"), float("nan")
    bpbs = [float(tot_bits[i].item()) / b_val for i in range(n_tau)]
    idx_1 = tau_grid.index(1.00)
    bpb_1 = bpbs[idx_1]
    best_i = int(min(range(n_tau), key=lambda i: bpbs[i]))
    if bpbs[best_i] <= bpb_1 - float(min_gain):
        return float(tau_grid[best_i]), bpbs[best_i], bpb_1
    return 1.0, bpb_1, bpb_1


# --------------------------------------------------------------------------------------------- Online Dual-Window Hyperball SWA
def snapshot_folded_cpu_state(model: M.Qwen3Plus) -> dict:
    sd = {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in model.state_dict().items()}
    if model.surface_rows is not None:
        folded = LEX.fold_surface_weight(model.embed.weight.detach(), model.surface_rows)
        sd["embed.weight"] = folded.to(device="cpu", dtype=torch.float32).clone()
    if model.head_surface_rows is not None:
        folded_h = LEX.fold_surface_weight(model.lm_head.weight.detach(), model.head_surface_rows)
        sd["lm_head.weight"] = folded_h.to(device="cpu", dtype=torch.float32).clone()
    return sd


class RunningSWA:
    """O(1)-RAM running FP32 accumulator with exact sphere projection ONLY on MuonH/AdamH keys."""

    def __init__(self, sphere_keys: set):
        self.sphere_keys = set(sphere_keys)
        self.sums = None
        self.count = 0

    def update(self, sd: dict):
        if self.sums is None:
            self.sums = {k: v.clone() for k, v in sd.items()}
        else:
            for k, acc in self.sums.items():
                acc.add_(sd[k])
        self.count += 1

    def finalize(self, ref_final: dict, sphere_alpha: float = 1.0) -> dict:
        n = float(self.count)
        alpha = float(sphere_alpha)
        out = {}
        for k, ref_v in ref_final.items():
            acc = self.sums[k] / n
            if alpha > 0.0 and k in self.sphere_keys and ref_v.ndim == 2:
                r_ref = torch.linalg.matrix_norm(ref_v).clamp(min=1e-10)
                r_cur = torch.linalg.matrix_norm(acc).clamp(min=1e-10)
                acc.mul_(1.0 + alpha * (r_ref / r_cur - 1.0))
            out[k] = acc
        return out


def build_swa_state(snaps: list, ref_final: dict, sphere_keys: set, sphere_alpha: float = 1.0) -> dict:
    n = float(len(snaps))
    alpha = float(sphere_alpha)
    out = {}
    for k, ref_v in ref_final.items():
        acc = torch.zeros_like(ref_v, dtype=torch.float32)
        for s in snaps:
            acc.add_(s[k])
        acc.div_(n)
        if alpha > 0.0 and k in sphere_keys and ref_v.ndim == 2:
            r_ref = torch.linalg.matrix_norm(ref_v).clamp(min=1e-10)
            r_cur = torch.linalg.matrix_norm(acc).clamp(min=1e-10)
            acc.mul_(1.0 + alpha * (r_ref / r_cur - 1.0))
        out[k] = acc
    return out


def broadcast_state(model: M.Qwen3Plus, world: int):
    if world <= 1:
        return
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    for b in model.buffers():
        dist.broadcast(b.data, src=0)


# --------------------------------------------------------------------------------------------- Causality & Stateless Self-Check
@torch.no_grad()
def verify_causality_and_stateless(out_dir: str, device: torch.device):
    w = M.load(out_dir, device)
    V = w.tok.vocab_size
    eos_id = w.eos_id
    L = min(128, int(w.context))
    half = L // 2
    g = torch.Generator(device="cpu").manual_seed(12345)
    seq_a = torch.randint(0, min(V, 10000), (L,), generator=g).tolist()
    seq_a = [x if x != eos_id else (x + 1) % V for x in seq_a]
    seq_b = list(seq_a)
    for i in range(half, L):
        seq_b[i] = (seq_b[i] + 17) % min(V, 10000)
        if seq_b[i] == eos_id:
            seq_b[i] = (seq_b[i] + 1) % V
    ta = torch.tensor([seq_a], dtype=torch.long, device=device)
    tb = torch.tensor([seq_b], dtype=torch.long, device=device)
    lg_a1 = w.logits(ta).float()
    lg_b = w.logits(tb).float()
    lg_a2 = w.logits(ta).float()
    assert lg_a1.ndim == 3 and lg_a1.shape[0] == 1 and lg_a1.shape[1] == L, f"Bad logits shape: {lg_a1.shape}"
    causal_diff = float((lg_a1[0, :half] - lg_b[0, :half]).abs().max().item())
    stateless_diff = float((lg_a1 - lg_a2).abs().max().item())
    return causal_diff, stateless_diff


# --------------------------------------------------------------------------------------------- Single Member Training
def train_one_member(
    m_idx: int,
    seed_m: int,
    member_budget_s: float,
    args,
    ctok, toks, cats, offs, shs, shard_of, eff_shards,
    resamp_p1, resamp_p2, val_docs, train_probe_docs,
    rank: int, world: int, device: torch.device, use_cuda: bool,
    t_proc_start: float, log0, do_compile: bool,
    split_dir: str = "", holdout_repos: set = None, train_res1_repos: set = None,
):
    use_m1_arch = (m_idx % 2 == 1) and int(args.m1_layers) > 0
    cfg = dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        hidden=int(args.m1_hidden) if use_m1_arch else int(args.hidden),
        inter=int(args.m1_inter) if use_m1_arch else int(args.inter),
        layers=int(args.m1_layers) if use_m1_arch else int(args.layers),
        heads=int(args.m1_heads) if use_m1_arch else int(args.heads),
        kv_heads=int(args.m1_kv_heads) if use_m1_arch else int(args.kv_heads),
        head_dim=int(args.head_dim),
        rope_theta=float(args.rope_theta),
        sliding_window_size=int(args.sliding_window),
        global_every=int(args.m1_global_every) if use_m1_arch else int(args.global_every),
        use_kv_sconv=bool(args.use_kv_sconv),
        sconv_init_std=float(args.sconv_init_std),
        use_value_embeds=bool(args.use_value_embeds),
        num_ve_tables=int(args.num_ve_tables),
        ve_gate_dim=int(args.ve_gate_dim),
        ve_gate_init_bias=float(args.ve_gate_init_bias),
        use_logit_softcap=bool(args.use_logit_softcap),
        softcap_scale=float(args.softcap_scale),
        softcap_shift=float(args.softcap_shift),
        softcap_div=float(args.softcap_div),
        head_tau=1.0,
        grad_ckpt=bool(args.grad_ckpt),
        seq_len=int(args.stage3_t),
    )
    model = M.Qwen3Plus(cfg).to(device=device, dtype=torch.float32)
    if args.use_surface_emb or args.use_surface_head:
        surf_specials = tuple(set((ctok.bos_id, ctok.eos_id, *ctok.special_tokens.values(), *ctok.system_bodies.values())))
        surf_rows = LEX.build_surface_rows(ctok.pb, range(ctok.vocab_size), specials=surf_specials)
        model.attach_surface_embedding(
            surf_rows, attach_embed=bool(args.use_surface_emb), attach_head=bool(args.use_surface_head)
        )
    model.init_weights(seed_m)
    broadcast_state(model, world)

    pc = M.param_counts(model)
    fa3_mod, fa3_glob, fa3_win = M.get_fa3_caps(cfg["heads"], cfg["kv_heads"], cfg["head_dim"])

    std_sc = (
        (not cfg["use_logit_softcap"])
        or (
            abs(cfg["softcap_scale"] - 23.0) < 1e-6
            and abs(cfg["softcap_shift"] - 5.0) < 1e-6
            and abs(cfg["softcap_div"] - 7.5) < 1e-6
        )
    )
    want_smem_ce = use_cuda and bool(args.use_smem_ce) and (args.loss_floor_s <= 0.0) and std_sc
    smem_ce_ok = False
    if want_smem_ce:
        smem_ce_ok = bool(CK.verify_dense_bf16_ce(cfg["vocab"], cfg["hidden"], device, logit_softcap=bool(cfg["use_logit_softcap"])))
        if world > 1:
            ok_t = torch.tensor([1 if smem_ce_ok else 0], dtype=torch.int32, device=device)
            dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            smem_ce_ok = bool(ok_t.item() == 1)

    log0(
        f"[M{m_idx}] Qwen3-Plus {cfg['layers']}Lx{cfg['hidden']}D I={cfg['inter']} "
        f"H={cfg['heads']}/{cfg['kv_heads']} hd={cfg['head_dim']} swa={cfg['sliding_window_size']} ge={cfg['global_every']} "
        f"sconv={cfg['use_kv_sconv']} ve={cfg['use_value_embeds']}(n={cfg['num_ve_tables']}) sc={cfg['use_logit_softcap']} "
        f"neftune={args.neftune_eta:.2f} | "
        f"total={pc['total_params']/1e6:.2f}M active={pc['active_total_params']/1e6:.2f}M "
        f"non_emb={pc['active_non_emb_params']/1e6:.2f}M ve={pc['ve_params']/1e6:.2f}M | "
        f"FA3(glob={fa3_glob},win={fa3_win}) SMEM_CE={smem_ce_ok}"
    )

    opt = Qwen3MuonH(
        model, wd_emb=args.wd_emb, wd_ve=args.wd_ve, lr_ve_scale=args.lr_ve_scale,
        beta2=args.beta2_base, max_grad_norm=args.max_grad_norm,
        head_row_eq=args.head_row_eq,
    )
    global _adamh_c
    if do_compile and use_cuda:
        M.compile_blocks()
        _adamh_c = torch.compile(_adamh)

    ce_ws = CK.DenseBF16CEWorkspace(args.ce_chunk, cfg["vocab"], cfg["hidden"], device, world=world) if smem_ce_ok else None
    gW = None if smem_ce_ok else torch.zeros_like(model.lm_head.weight)
    args_stats = torch.zeros(2, dtype=torch.float32, device=device)
    group_of = {}
    for p in opt.muon:
        group_of[p] = "muon"
    for p in opt.adam_params:
        group_of[p] = "adam"
    works = {"muon": [], "head": [], "adam": []}

    if world > 1:
        def _reduce_hook(p):
            works[group_of[p]].append(dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True))
        for p in group_of:
            p.register_post_accumulate_grad_hook(_reduce_hook)

    def wait(group: str):
        for wk in works[group]:
            wk.wait()
        works[group] = []

    def run_ce(h_in, tgt_in, w_in, tau_in, am_in, stats_out):
        if smem_ce_ok:
            W_eff = (
                LEX.fold_surface_weight(model.lm_head.weight, model.head_surface_rows)
                if model.head_surface_rows is not None
                else model.lm_head.weight
            )
            W_bf = W_eff.to(torch.bfloat16)
            w_mean = w_in.sum()
            w_work = dist.all_reduce(w_mean, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
            am_use = am_in if am_in is not None else torch.zeros_like(w_in)
            loss_val = CK.FusedDenseBF16CE.apply(
                h_in.to(torch.bfloat16), W_bf, tgt_in, w_in, am_use, w_mean, w_work, 1.0,
                ce_ws, None, None, stats_out, None, 0.0, True, bool(cfg["use_logit_softcap"]),
            )
            if model.head_surface_rows is not None:
                LEX.scatter_surface_grad_(ce_ws.gW_fp32, model.head_surface_rows)
            return loss_val, ce_ws.gW_fp32
        loss_val = InPlaceChunkedCE.apply(
            h_in, model.lm_head.weight, tgt_in, w_in, tau_in, args.loss_floor_s, am_in,
            args.ce_chunk, gW, stats_out, model.head_surface_rows,
            cfg["use_logit_softcap"], cfg["softcap_scale"], cfg["softcap_shift"], cfg["softcap_div"],
        )
        return loss_val, gW

    layer_windows = [blk.window for blk in model.layers]
    epoch_cache_p1 = {}
    epoch_cache_p2 = {}

    def make_pack_fn(phase: int):
        resamp = resamp_p1 if phase == 1 else resamp_p2
        mw = args.p1_max_wins if phase == 1 else args.p2_max_wins
        jitter = (phase == 1)
        def _pack(T: int, ep: int):
            return DI.pack_epoch_sharded_bins(
                offs, T, shard_of, eff_shards, resamp, shs,
                max_wins_per_sess=mw, ctx_warmup=min(4096, T // 8),
                epoch=ep, offset_jitter=jitter, seed=seed_m + phase * 1000,
                layer_windows=layer_windows,
            )
        return _pack

    extra_mgr = None
    if bool(args.use_extra) and split_dir:
        extra_mgr = ES.ExtraCurriculumManager(
            split_dir=split_dir,
            ctok=ctok,
            tagger=DI.ToolArgsTokenTagger(ctok),
            rank=rank,
            world=world,
            seed=seed_m + 700,
            exclude_repos=holdout_repos,
            train_res1_repos=train_res1_repos,
            p_t0_plateau=args.extra_p_t0,
            p_t1_plateau=args.extra_p_t1,
            mid_start=args.extra_mid_start,
            cool_start=args.extra_cool_start,
            t0_r2_keep=args.extra_t0_r2_keep,
            t1_r2_keep=args.extra_t1_r2_keep,
            t0_res0_prob=args.extra_t0_res0_prob,
            t0_unk_prob=args.extra_t0_unk_prob,
        )
        # Start discovery & queue prefill in background before torch.compile warmup (0.0s stall)
        extra_mgr.start()

    def make_loader(stage_idx: int, start_ep: int = 0, start_frac: float = 0.0, use_extra_mgr: bool = True):
        if stage_idx == 1:
            T_s, phase, ec = int(args.stage1_t), 1, epoch_cache_p1
        elif stage_idx == 2:
            T_s, phase, ec = int(args.stage2_t), 1, epoch_cache_p1
        else:
            T_s, phase, ec = int(args.stage3_t), 2, epoch_cache_p2
        bl_s = max(1, int(args.tokens_per_gpu) // T_s)
        B_s = bl_s * world
        return DI.StageLoader(
            toks, cats, T_s, B_s, rank, world,
            data_seed=seed_m + stage_idx * 31,
            bos_id=int(ctok.bos_id), eos_id=int(ctok.eos_id),
            work_match_block=args.work_match_block,
            epoch_cache=ec, pack_fn=make_pack_fn(phase),
            start_ep=start_ep, start_frac=start_frac,
            extra_mgr=(extra_mgr if use_extra_mgr else None),
        )

    cur_stage = 1
    loader = make_loader(1, 0, 0.0, use_extra_mgr=(not (do_compile and use_cuda)))
    stage_steps = 0

    try:
        t_c0 = time.perf_counter()
        if do_compile and use_cuda:
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            lut0 = build_role_weight_lut(0.0, args.w_ctx_min, device, extra_role_gate=bool(args.extra_role_gate))
            for _ in range(2):
                ids, cu, tgt, cat, val = loader.next(device)
                h = model.hidden(ids, cu)
                w_tok = lut0[cat.long()] * val.float()
                loss, gW_ref = run_ce(h, tgt, w_tok, None, None, None)
                if world > 1:
                    works["head"].append(dist.all_reduce(gW_ref, op=dist.ReduceOp.AVG, async_op=True))
                loss.backward()
                model.lm_head.weight.grad = gW_ref
                opt.step(0.0, 0.0, args.beta2_base, wait)
                for p in model.parameters():
                    p.grad = None
            torch.cuda.synchronize()
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            for b in opt.buf:
                b.zero_()
            opt.h_mu.zero_()
            opt.h_nu.zero_()
            opt.t = 0
            opt.b2_prod = 1.0
            opt.adam.state.clear()
            del init_sd
            torch.cuda.empty_cache()
            loader.stop()
            loader = make_loader(1, 0, 0.0, use_extra_mgr=True)
            log0(f"[M{m_idx}] torch.compile warmup done in {time.perf_counter() - t_c0:.1f}s")

        extra_active = False
        if extra_mgr is not None:
            extra_active = bool(extra_mgr.wait_discovery(timeout=15.0))
        if world > 1:
            ea_t = torch.tensor([1 if extra_active else 0], dtype=torch.int32, device=device)
            dist.all_reduce(ea_t, op=dist.ReduceOp.MIN)
            extra_active = bool(ea_t.item() == 1)
        if not extra_active and extra_mgr is not None:
            extra_mgr.set_t_frac(1.0)
        reg_scale = 0.5 if (extra_active and bool(args.extra_soften_reg)) else 1.0
        if extra_mgr is not None:
            log0(
                f"[M{m_idx}] ExtraCurriculum active={extra_active} reg_scale={reg_scale:.2f} "
                f"mix=({args.extra_p_t0:.2f}/{args.extra_p_t1:.2f} -> 0@[{args.extra_mid_start:.2f},{args.extra_cool_start:.2f}]) "
                f"curated={extra_mgr.curation_info}"
            )

        t_train_start = time.perf_counter()
        train_budget_s = max(5.0, member_budget_s - (t_train_start - t_c0 if do_compile and use_cuda else 0.0))
        log0(f"[M{m_idx}] Training budget: {train_budget_s:.1f}s (seed={seed_m})")

        probe_fracs = [0.25, 0.50, 0.72]
        next_probe_i = 0
        swa_long = RunningSWA(opt.sphere_keys)
        swa_short = RunningSWA(opt.sphere_keys)
        swa_start_use = max(float(args.swa_start_frac), float(args.extra_cool_start)) if extra_active else float(args.swa_start_frac)
        swa_short_use = max(float(args.swa_short_frac), min(0.92, swa_start_use + 0.08))
        swa_interval = max(0.003, (1.0 - swa_start_use) / max(1, int(args.swa_max_snaps)))
        next_swa_frac = swa_start_use

        step = 0
        total_tokens = 0
        loss_ema = 0.0
        args_loss_ema = 0.0
        log_path = os.path.join(args.out, f"train_log_m{m_idx}.jsonl" if args.num_models > 1 else "train_log.jsonl")
        log_f = open(log_path, "w", encoding="utf-8") if rank == 0 else None
        probe_history = []
        sync_buf = torch.zeros(2, dtype=torch.float64, device=device)

        cd_start = max(args.warmup_frac, 1.0 - args.cooldown_frac)
        model.train()
        while True:
            if rank == 0:
                elapsed_tr = time.perf_counter() - t_train_start
                if args.max_steps > 0:
                    frac = min(1.0, float(step) / float(args.max_steps))
                    stop_flag = 1.0 if step >= args.max_steps else 0.0
                else:
                    frac = min(1.0, elapsed_tr / train_budget_s)
                    stop_flag = 1.0 if elapsed_tr >= train_budget_s else 0.0
                sync_buf[0] = frac
                sync_buf[1] = stop_flag
            if world > 1:
                dist.broadcast(sync_buf, src=0)
            frac = float(sync_buf[0].item())
            if float(sync_buf[1].item()) >= 0.5:
                break

            if extra_mgr is not None:
                extra_mgr.set_t_frac(frac)

            want_stage = 1 if frac < args.stage2_frac else (2 if frac < args.stage3_frac else 3)
            if want_stage != cur_stage:
                ep_cur, ep_frac = loader.cursor_state(stage_steps)
                loader.stop()
                cur_stage = want_stage
                s_ep = 0 if cur_stage == 3 else ep_cur
                s_fr = 0.0 if cur_stage == 3 else ep_frac
                loader = make_loader(cur_stage, s_ep, s_fr, use_extra_mgr=True)
                stage_steps = 0
                log0(f"[M{m_idx}] Stage -> {cur_stage} (T={loader.T}, bl={loader.bl}, N_loc={loader.N_loc}) at step={step} frac={frac:.3f}")

            if frac < args.drop_anneal_start:
                d_scale = 1.0
            else:
                d_scale = max(0.0, 1.0 - (frac - args.drop_anneal_start) / max(1e-6, 1.0 - args.drop_anneal_start))
            emb_d_scale = d_scale if bool(args.emb_drop_anneal) else 1.0
            if frac <= args.neftune_anneal_start:
                nef_cur = float(args.neftune_eta) * reg_scale
            elif frac >= args.neftune_anneal_end:
                nef_cur = 0.0
            else:
                nef_cur = float(args.neftune_eta) * reg_scale * (
                    1.0 - (frac - args.neftune_anneal_start) / max(1e-6, args.neftune_anneal_end - args.neftune_anneal_start)
                )
            model.set_dropout(args.emb_drop * reg_scale * emb_d_scale, args.mlp_drop * reg_scale * d_scale, neftune_eta=nef_cur)
            head_drop_p = args.head_drop * reg_scale * d_scale

            lrf = wsd_power_lr_factor(frac, args.warmup_frac, args.cooldown_frac, args.min_lr_frac, args.cooldown_power)
            lr_m = args.lr_muon * lrf
            lr_a = args.lr_adam * lrf
            if frac < cd_start:
                b2_cur = args.beta2_base
            else:
                p_cd = min(1.0, (frac - cd_start) / max(1e-6, 1.0 - cd_start))
                b2_cur = args.beta2_base + (args.beta2_cool - args.beta2_base) * p_cd

            ids, cu, tgt, cat, val = loader.next(device)
            stage_steps += 1
            cat_l = cat.long()
            lut = build_role_weight_lut(frac, args.w_ctx_min, device, extra_role_gate=bool(args.extra_role_gate))
            w_tok = lut[cat_l] * val.float()
            fl_lut = build_loss_floor_lut(
                frac, args.tau_synth, args.tau_ctx, args.floor_anneal_start, args.floor_anneal_end, device
            ) if args.loss_floor_s > 0.0 else None
            tau_tok = fl_lut[cat_l] if fl_lut is not None else None
            cat_base = cat % 10
            args_mask = (((cat_base == 6) | (cat_base == 7) | (cat_base == 9)) & val).float()

            h = model.hidden(ids, cu)
            if head_drop_p > 0.0:
                h = F.dropout(h, p=head_drop_p, training=True)
            loss, gW_ref = run_ce(h, tgt, w_tok, tau_tok, args_mask, args_stats)
            if world > 1:
                works["head"].append(dist.all_reduce(gW_ref, op=dist.ReduceOp.AVG, async_op=True))
            loss.backward()
            model.lm_head.weight.grad = gW_ref
            opt_stats = opt.step(lr_m, lr_a, b2_cur, wait)
            for p in model.parameters():
                p.grad = None

            step += 1
            total_tokens += int(loader.N_loc) * world
            lv = float(loss.item())
            al_c = float(args_stats[1].item())
            al_v = float(args_stats[0].item()) / max(1.0, al_c) if al_c > 0.0 else lv
            loss_ema = lv if step == 1 else (0.95 * loss_ema + 0.05 * lv)
            args_loss_ema = al_v if step == 1 else (0.95 * args_loss_ema + 0.05 * al_v)

            if step == 1 or step % args.log_every == 0:
                dt_tr = max(1e-3, time.perf_counter() - t_train_start)
                tok_s = total_tokens / dt_tr
                ext_s = ""
                if extra_mgr is not None and extra_active:
                    es = extra_mgr.stats()
                    ext_s = f" ext={es['share_t0']:.2f}/{es['share_t1']:.2f}(q={es['t0_q']}/{es['t1_q']})"
                log0(
                    f"[M{m_idx}] step={step:5d} stg={cur_stage}(T={loader.T}) frac={frac:.3f} tok={total_tokens/1e6:6.1f}M "
                    f"tok/s={tok_s/1e3:6.1f}K loss={loss_ema:.4f} args={args_loss_ema:.4f} "
                    f"lr={lr_m:.5f} b2={b2_cur:.4f} gn={opt_stats['gnorm_muon']:.2f}{ext_s}"
                )
                if log_f is not None:
                    log_f.write(json.dumps({
                        "member": m_idx, "step": step, "stage": cur_stage, "T": loader.T, "frac": round(frac, 4),
                        "tokens": total_tokens, "wall_s": round(time.perf_counter() - t_proc_start, 2),
                        "tok_s": round(tok_s, 1), "loss": round(lv, 5), "loss_ema": round(loss_ema, 5),
                        "args_loss": round(al_v, 5), "args_ema": round(args_loss_ema, 5),
                        "lr_muon": round(lr_m, 6), "beta2": round(b2_cur, 5),
                    }) + "\n")
                    log_f.flush()

            if next_probe_i < len(probe_fracs) and frac >= probe_fracs[next_probe_i] and val_docs:
                tr_bpb = eval_probe_bpb(model, ctok, toks, offs, train_probe_docs, args.stage3_t, rank, world, device, args.probe_max_wins)
                va_bpb = eval_probe_bpb(model, ctok, toks, offs, val_docs, args.stage3_t, rank, world, device, args.probe_max_wins)
                gap = va_bpb - tr_bpb
                probe_history.append({
                    "frac": round(frac, 3), "step": step, "tokens": total_tokens,
                    "train_res1_bpb": round(tr_bpb, 6), "val_res1_bpb": round(va_bpb, 6),
                    "mem_gap": round(gap, 6),
                })
                log0(
                    f"[M{m_idx}] PROBE@{frac:.2f} (step={step}, tok={total_tokens/1e6:.1f}M): "
                    f"train_res1={tr_bpb:.5f} val_res1={va_bpb:.5f} mem_gap={gap:+.5f}"
                )
                next_probe_i += 1

            if frac >= next_swa_frac and swa_long.count < args.swa_max_snaps:
                if rank == 0:
                    snap_sd = snapshot_folded_cpu_state(model)
                    swa_long.update(snap_sd)
                    if frac >= swa_short_use:
                        swa_short.update(snap_sd)
                    del snap_sd
                next_swa_frac = frac + swa_interval
    finally:
        loader.stop()
        if extra_mgr is not None:
            extra_mgr.stop()

    # Fold SurfaceEmbedding & select Dual-Window Partial-Sphere Hyperball SWA on unseen val_res1
    model.set_dropout(0.0, 0.0, neftune_eta=0.0)
    model.fold_surface_into_embed()
    model.eval()

    final_sd = {k: v.detach().to(device="cpu", dtype=torch.float32).clone() for k, v in model.state_dict().items()}
    if rank == 0:
        swa_long.update(final_sd)
        swa_short.update(final_sd)

    cand_names = ["final"]
    cand_sds = [final_sd]
    if rank == 0 and swa_long.count >= 2:
        try:
            lin_long_sd = swa_long.finalize(final_sd, sphere_alpha=0.0)
            sph05_long_sd = swa_long.finalize(final_sd, sphere_alpha=0.5)
            sph07_long_sd = swa_long.finalize(final_sd, sphere_alpha=0.7)
            sph10_long_sd = swa_long.finalize(final_sd, sphere_alpha=1.0)
            cand_names.extend(["lin_long", "sph05_long", "sph07_long", "sph10_long"])
            cand_sds.extend([lin_long_sd, sph05_long_sd, sph07_long_sd, sph10_long_sd])
            if swa_short.count >= 2:
                sph05_short_sd = swa_short.finalize(final_sd, sphere_alpha=0.5)
                sph07_short_sd = swa_short.finalize(final_sd, sphere_alpha=0.7)
                sph10_short_sd = swa_short.finalize(final_sd, sphere_alpha=1.0)
                cand_names.extend(["sph05_short", "sph07_short", "sph10_short"])
                cand_sds.extend([sph05_short_sd, sph07_short_sd, sph10_short_sd])
            else:
                sph07_short_sd = sph07_long_sd
            cand_names.append("blend07_long")
            cand_sds.append(build_swa_state([sph07_long_sd, final_sd], final_sd, opt.sphere_keys, sphere_alpha=0.7))
            cand_names.append("blend07_short")
            cand_sds.append(build_swa_state([sph07_short_sd, final_sd], final_sd, opt.sphere_keys, sphere_alpha=0.7))
        except Exception:
            traceback.print_exc()
            cand_names = ["final"]
            cand_sds = [final_sd]

    n_cands_t = torch.tensor([len(cand_names)], dtype=torch.long, device=device)
    if world > 1:
        dist.broadcast(n_cands_t, src=0)
    n_cands = int(n_cands_t.item())

    swa_scores = {}
    best_idx = 0
    best_val = float("inf")
    head_tau = 1.0
    val_lps = None
    val_bytes = 0.0
    if val_docs:
        for ci in range(n_cands):
            if ci > 0:
                if rank == 0:
                    try:
                        model.load_state_dict(cand_sds[ci], strict=True)
                    except Exception:
                        traceback.print_exc()
                broadcast_state(model, world)
            va_bpb = eval_probe_bpb(model, ctok, toks, offs, val_docs, args.stage3_t, rank, world, device, args.probe_max_wins)
            if rank == 0:
                cname = cand_names[ci]
                swa_scores[cname] = round(va_bpb, 6)
                if va_bpb < best_val:
                    best_val = va_bpb
                    best_idx = ci
        if rank == 0:
            try:
                model.load_state_dict(cand_sds[best_idx], strict=True)
            except Exception:
                traceback.print_exc()
        broadcast_state(model, world)

        head_tau, cal_val, raw_val = calibrate_head_tau(
            model, ctok, toks, offs, val_docs, args.stage3_t, rank, world, device, args.probe_max_wins
        )
        cfg["head_tau"] = float(head_tau)
        model.c["head_tau"] = float(head_tau)
        if head_tau != 1.0:
            best_val = cal_val

        tr_fin = eval_probe_bpb(model, ctok, toks, offs, train_probe_docs, args.stage3_t, rank, world, device, args.probe_max_wins)
        if args.num_models > 1:
            _, val_lps, val_bytes = eval_probe_bpb(
                model, ctok, toks, offs, val_docs, args.stage3_t, rank, world, device,
                args.probe_max_wins, collect_target_logprobs=True,
            )
        if rank == 0:
            winner_name = cand_names[best_idx]
            probe_history.append({
                "frac": 1.0, "step": step, "tokens": total_tokens, "winner": winner_name,
                "swa_long_n": swa_long.count, "swa_short_n": swa_short.count,
                "head_tau": round(head_tau, 4),
                "train_res1_bpb": round(tr_fin, 6), "val_res1_bpb": round(best_val, 6),
                "mem_gap": round(best_val - tr_fin, 6),
            })
            log0(
                f"[M{m_idx}] SWA selection (n_long={swa_long.count}, n_short={swa_short.count}): {swa_scores} -> WINNER={winner_name} "
                f"| post_sc_tau={head_tau:.3f} (raw={raw_val:.5f} -> cal={best_val:.5f}, train_res1={tr_fin:.5f}, mem_gap={best_val - tr_fin:+.5f})"
            )

    bf16_sd = None
    if rank == 0:
        bf16_sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in model.state_dict().items()}
    if log_f is not None:
        log_f.close()

    info = {
        "member": m_idx, "seed": seed_m, "config": cfg, "param_counts": pc,
        "steps": step, "tokens": total_tokens, "probe_history": probe_history,
        "swa_scores": swa_scores, "swa_winner": cand_names[best_idx] if rank == 0 else "final",
        "swa_long_n": swa_long.count, "swa_short_n": swa_short.count,
        "head_tau": round(head_tau, 4),
        "val_res1_bpb": round(best_val, 6) if math.isfinite(best_val) else None,
        "extra_active": bool(extra_active),
        "extra_curation": (extra_mgr.curation_info if extra_mgr is not None else {}),
        "extra_stats": (extra_mgr.stats() if extra_mgr is not None else {}),
    }
    del model, opt, gW, ce_ws, cand_sds, swa_long, swa_short, final_sd
    gc.collect()
    if use_cuda:
        torch.cuda.empty_cache()
    return bf16_sd, val_lps, val_bytes, info


# --------------------------------------------------------------------------------------------- Main
def main():
    t_proc_start = time.perf_counter()
    args = parse()
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    ctok, toks, cats, offs, phs, shs, meta, setup_info = DI.run_pre_cuda_fused_setup(
        data_dir=args.data, out_dir=args.out, vocab=args.vocab, fit_docs=args.fit_docs,
        seed=args.seed, rank=rank, world=world, max_docs=args.max_docs, workers=args.workers,
    )
    tmp_dir = setup_info["tmp_dir"]

    try:
        use_cuda = torch.cuda.is_available()
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            torch.backends.cuda.matmul.allow_tf32 = True
        else:
            device = torch.device("cpu")

        if world > 1:
            backend = "nccl" if use_cuda else "gloo"
            dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30))

        def log0(msg: str):
            if rank == 0:
                print(f"[{time.perf_counter() - t_proc_start:6.1f}s] {msg}", flush=True)

        log0(
            f"Pre-CUDA setup done in {setup_info['setup_s']:.1f}s "
            f"(bpe={setup_info['bpe_s']}s retok+tag={setup_info['retok_s']}s meta={setup_info['meta_s']}s ok={setup_info['meta_ok']}) | "
            f"docs={setup_info['n_docs']} toks={setup_info['total_toks']:,} V={ctok.vocab_size} eos={ctok.eos_id}"
        )

        val_docs, train_probe_docs, train_excl = DI.pick_matched_probe_docs(
            offs, meta, phs, k_val=args.k_val_probe, k_train=args.k_train_probe,
            seed=args.seed, pre_excl=setup_info.get("pre_excl"),
        )
        shard_of, _, eff_shards = DI.assign_shards_from_prompt_hashes(phs, args.n_shards, args.seed)
        p_inc_p1, st_p1 = DI.compute_selection_plan(
            offs, meta, args.p1_tier_a, args.p1_res0_rel, args.p1_dup_rel, args.repo_alpha, exclude_docs=train_excl
        )
        p_inc_p2, st_p2 = DI.compute_selection_plan(
            offs, meta, args.p2_tier_a, args.p2_res0_rel, args.p2_dup_rel, args.repo_alpha, exclude_docs=train_excl
        )
        log0(f"Probe: val_res1={len(val_docs)} train_res1={len(train_probe_docs)} excl={len(train_excl)} | P1={st_p1} | P2={st_p2}")

        split_dir = args.data if os.path.isfile(os.path.join(args.data, "tokens.bin")) else os.path.join(args.data, "train")
        holdout_repos = {meta[1][int(i)] for i in train_excl if int(i) < len(meta[1]) and meta[1][int(i)]}
        train_res1_repos = {
            meta[1][i] for i in range(min(len(meta[0]), len(meta[1])))
            if int(meta[0][i]) == 1 and meta[1][i]
        }
        log0(f"Repo novelty sets: holdout_repos={len(holdout_repos)} train_res1_repos={len(train_res1_repos)}")

        K = max(1, int(args.num_models))
        rem_total_s = max(10.0, float(args.total_wall_s) - (time.perf_counter() - t_proc_start) - float(args.reserve_end_s))
        per_member_s = rem_total_s / float(K)

        member_sds = []
        member_lps = []
        member_infos = []
        val_bytes = 0.0
        for mi in range(K):
            if mi > 0 and bool(args.compile) and hasattr(torch, "_dynamo"):
                torch._dynamo.reset()
            seed_m = args.seed + mi * 1009
            resamp_p1 = DI.GoldenEpochResampler(p_inc_p1, seed=seed_m + 11)
            resamp_p2 = DI.GoldenEpochResampler(p_inc_p2, seed=seed_m + 22)
            sd_m, lps_m, vb_m, info_m = train_one_member(
                mi, seed_m, per_member_s, args,
                ctok, toks, cats, offs, shs, shard_of, eff_shards,
                resamp_p1, resamp_p2, val_docs, train_probe_docs,
                rank, world, device, use_cuda, t_proc_start, log0,
                do_compile=bool(args.compile),
                split_dir=split_dir, holdout_repos=holdout_repos, train_res1_repos=train_res1_repos,
            )
            member_sds.append(sd_m)
            member_lps.append(lps_m)
            member_infos.append(info_m)
            val_bytes = vb_m

        best_w = [1.0 / K] * K
        best_ens_bpb = float("inf")
        if K == 2 and val_docs and member_lps[0] is not None and member_lps[1] is not None:
            alphas = (0.0, 0.25, 0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 1.0)
            cand_bits = torch.zeros(len(alphas), dtype=torch.float64, device=device)
            if member_lps[0].numel() > 0:
                lp0 = member_lps[0].to(device=device, dtype=torch.float64)
                lp1 = member_lps[1].to(device=device, dtype=torch.float64)
                ln2 = math.log(2.0)
                for ai, a in enumerate(alphas):
                    if a == 0.0:
                        mix = lp1
                    elif a == 1.0:
                        mix = lp0
                    else:
                        mix = torch.logaddexp(lp0 + math.log(a), lp1 + math.log(1.0 - a))
                    cand_bits[ai] = -mix.sum() / ln2
            if world > 1:
                dist.all_reduce(cand_bits, op=dist.ReduceOp.SUM)
            if rank == 0 and val_bytes > 0.0:
                for ai, a in enumerate(alphas):
                    bpb_a = float(cand_bits[ai].item()) / val_bytes
                    if bpb_a < best_ens_bpb:
                        best_ens_bpb = bpb_a
                        best_w = [a, 1.0 - a]
                log0(f"Static Ensemble tune on unseen val_res1: weights={best_w} bpb={best_ens_bpb:.5f}")

        if rank == 0:
            ensemble_meta = None
            if K == 1:
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(member_infos[0]["config"], f, indent=2)
                w_tmp = os.path.join(args.out, "weights.pt.tmp")
                torch.save(member_sds[0], w_tmp)
                os.replace(w_tmp, os.path.join(args.out, "weights.pt"))
            else:
                active_m = [(i, wi) for i, wi in enumerate(best_w) if wi > 0.0]
                if len(active_m) == 1:
                    mi = active_m[0][0]
                    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                        json.dump(member_infos[mi]["config"], f, indent=2)
                    w_tmp = os.path.join(args.out, "weights.pt.tmp")
                    torch.save(member_sds[mi], w_tmp)
                    os.replace(w_tmp, os.path.join(args.out, "weights.pt"))
                else:
                    members_spec = []
                    w_list = []
                    for i, wi in active_m:
                        mdir_name = f"m{i}"
                        mdir = os.path.join(args.out, mdir_name)
                        os.makedirs(mdir, exist_ok=True)
                        with open(os.path.join(mdir, "config.json"), "w", encoding="utf-8") as f:
                            json.dump(member_infos[i]["config"], f, indent=2)
                        w_tmp = os.path.join(mdir, "weights.pt.tmp")
                        torch.save(member_sds[i], w_tmp)
                        os.replace(w_tmp, os.path.join(mdir, "weights.pt"))
                        members_spec.append({"dir": mdir_name})
                        w_list.append(float(wi))
                    ensemble_meta = {"members": members_spec, "weights": w_list, "seq_len": int(args.stage3_t)}
                    with open(os.path.join(args.out, "ensemble.json"), "w", encoding="utf-8") as f:
                        json.dump(ensemble_meta, f, indent=2)

            cau_diff, sl_diff = verify_causality_and_stateless(args.out, device)
            total_s = time.perf_counter() - t_proc_start
            summary = {
                "arch": "qwen3_plus_pure_trunk",
                "num_models": K,
                "ensemble": ensemble_meta,
                "members": member_infos,
                "total_train_py_s": round(total_s, 2),
                "setup_info": {k: v for k, v in setup_info.items() if k != "pre_excl"},
                "phase1_sampler": st_p1,
                "phase2_sampler": st_p2,
                "causal_max_diff": cau_diff,
                "stateless_max_diff": sl_diff,
            }
            with open(os.path.join(args.out, "run_summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            log0(
                f"DONE total_train_py_s={total_s:.1f}s | K={K} causal_diff={cau_diff:.2e} stateless_diff={sl_diff:.2e}"
            )
            assert cau_diff <= 1e-3, f"Causality check failed: {cau_diff}"
            assert sl_diff <= 1e-5, f"Stateless check failed: {sl_diff}"

        if world > 1:
            dist.barrier()
            dist.destroy_process_group()
    finally:
        DI.cleanup_retok_dir(tmp_dir, rank)


if __name__ == "__main__":
    main()
