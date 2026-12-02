"""[A][60m] HybridRelFA3-Inkling scaled pure trunk training pipeline (`sr-08/exp05-inkling-relfa3-60m`).

Combines:
  - Pre-CUDA 64-worker `IsoHomoCopyTikTok` 32K BPE fit + 9-category transducer-canonicalized pre-tagger (`~34 s`)
  - `HybridRelFA3Inkling`: 20x local `sliding-1024` RelLag Triton visits + 4x global `SM90-FA3` 32K RoPE/KeyShift/Recency
    visits, `<eos>`-isolated static & dynamic 4-tap K/V short convolutions, Block AttnRes, and cross-pass MessageGate
  - Compile-away `SurfaceEmbedding` (folded into `embed.weight` pre-save -> `0 ms` scoring cost)
  - 396-CTA Hopper SM90 pure-BF16 SMEM `HomoConj-CE` + detached `<tool_call>` `ToolCallMTPAdapter` (`k=2, 3`)
  - Race-free single-collective `HybridMuonH` (`MuonH` + `AdamH` + decoupled `AdamW`) on looped parameters
  - `(1 - tau)^1.5` cooldown + Multi-Horizon Frobenius-Sphere SWA/BEMA selection on unseen-repo `/data/train` holdout
  - Zero pointer, zero copy-mixer, zero TTA (Group A Rule 1).
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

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

from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import cuda_kernels as CK
import data_pipeline as DP
import lexical
import model as M

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

PE_COEFFS = (
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
)


def polar_express(G: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Batched 5-step minimax-optimal Polar Express (`G: [n, d_out, d_in]` -> `[n, d_out, d_in]`, Amsel et al. 2025)."""
    tr = G.shape[-2] > G.shape[-1]
    X = (G.mT if tr else G).float()
    X = X / (torch.linalg.matrix_norm(X, keepdim=True) * 1.02 + eps)
    if G.is_cuda:
        X = X.to(torch.bfloat16)
    for a, b, c in PE_COEFFS:
        S = X @ X.mT
        X = a * X + (b * S + c * (S @ S)) @ X
    X = X.float()
    return X.mT if tr else X


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    # Trunk geometry (`[A][15m]` default: D=768, I=1792, H=12, KV=4, hd=64, L=12 x P=3 = 24 visits)
    ap.add_argument("--hidden", type=int, default=M.CONFIG["hidden"])
    ap.add_argument("--inter", type=int, default=M.CONFIG["inter"])
    ap.add_argument("--layers", type=int, default=M.CONFIG["layers"])
    ap.add_argument("--heads", type=int, default=M.CONFIG["heads"])
    ap.add_argument("--kv_heads", type=int, default=M.CONFIG["kv_heads"])
    ap.add_argument("--head_dim", type=int, default=M.CONFIG["head_dim"])
    ap.add_argument("--rope_dim", type=int, default=M.CONFIG["rope_dim"])
    ap.add_argument("--key_shift_dim", type=int, default=M.CONFIG["key_shift_dim"])
    ap.add_argument("--recency_dim", type=int, default=M.CONFIG["recency_dim"])
    ap.add_argument("--rope_theta", type=float, default=M.CONFIG["rope_theta"])
    ap.add_argument("--d_rel", type=int, default=M.CONFIG["d_rel"])
    ap.add_argument("--rel_extent", type=int, default=M.CONFIG["rel_extent"])
    ap.add_argument("--sliding_window_size", type=int, default=M.CONFIG["sliding_window_size"])
    ap.add_argument("--loop_start", type=int, default=M.CONFIG["loop_start"])
    ap.add_argument("--loop_end", type=int, default=M.CONFIG["loop_end"])
    ap.add_argument("--num_passes", type=int, default=M.CONFIG["loop_num_passes"])
    ap.add_argument("--loop_gate_rank", type=int, default=M.CONFIG["loop_gate_rank"])
    ap.add_argument("--checkpoint_loop", type=int, default=1)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    # Batch & constant-N_local (32,768) two-stage length curriculum
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--stage_curriculum", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.45)
    ap.add_argument("--stage2_end", type=float, default=0.75)
    # Optimizer & `(1 - tau)^1.5` cooldown schedule
    ap.add_argument("--warmup_steps", type=int, default=60)
    ap.add_argument("--wsd_decay", type=float, default=0.45)
    ap.add_argument("--cd_power", type=float, default=1.5)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--wd_emb", type=float, default=0.03)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    # Within-Repo PPS & Sharded Packing
    ap.add_argument("--tier_a_frac", type=float, default=0.80)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.55)
    ap.add_argument("--dup_rel", type=float, default=0.30)
    ap.add_argument("--stratify_shards", type=int, default=8)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=32)
    ap.add_argument("--meta_timeout_s", type=float, default=360.0)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.72)
    # Tokenizer fit & retok
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=4200)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    # Proper-scoring role weights (`synth_prior = 0` in tail) + HomoConj-CE + Detached `<tool_call>` MTP
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.18)
    ap.add_argument("--w_args_copy", type=float, default=0.98)
    ap.add_argument("--w_copy_src", type=float, default=0.40)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.65)
    ap.add_argument("--anneal_min", type=float, default=0.18)
    ap.add_argument("--beta_conj_max", type=float, default=0.08)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # CE kernel + Holdout / SWA / BEMA + Wall-clock target (`[A][60m]` total <= 3600s: ~3375s train + ~125s score)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--holdout_docs", type=int, default=32)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_every", type=int, default=8)
    ap.add_argument("--swa_wide_start", type=float, default=0.72)
    ap.add_argument("--bema_start", type=float, default=0.76)
    ap.add_argument("--swa_tight_start", type=float, default=0.88)
    ap.add_argument("--bema_decay", type=float, default=0.96)
    ap.add_argument("--bema_beta", type=float, default=0.25)
    ap.add_argument("--target_train_wall", type=float, default=3360.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=25)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: float) -> torch.Tensor:
    """Frobenius-sphere norm-preserving update per matrix (`P: [n, r, c]`)."""
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * (pn / un)
    return newp * (pn / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10))


def clip_grads_(grads, max_norm: float):
    if not grads:
        return 0.0
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    scale = torch.clamp(max_norm / norm.clamp(min=1e-12), max=1.0)
    torch._foreach_mul_(grads, scale)
    return norm


class HybridMuonH:
    """Race-free looped-trunk True-Axis `PE-NorMuonH` + `AdamH(lm_head)` + decoupled `AdamW(embed + 1D/3D)`
    with single flat-buffer post-backward `all_reduce` and Multi-Horizon Frobenius-Sphere SWA/BEMA.
    """

    def __init__(
        self,
        model: M.HybridRelFA3Inkling,
        wd_emb: float = 0.03,
        momentum: float = 0.95,
        muon_beta2: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
    ):
        self.model = model
        self.base_m = float(momentum)
        self.muon_b2 = float(muon_beta2)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)

        self.head = model.lm_head.weight
        self.muon = [p for blk in model.layers for _, p in blk.named_parameters() if p.ndim == 2]
        muon_ids = {id(p) for p in self.muon}
        self.emb_param = model.embed.weight
        self.other_adam = [
            p for p in model.parameters()
            if (id(p) != id(self.head)) and (id(p) != id(self.emb_param)) and (id(p) not in muon_ids)
        ]
        self.adam_params = [self.emb_param] + self.other_adam

        # Verify exact partition of all model parameters
        all_p = list(model.parameters())
        assert sum(p.numel() for p in self.muon + [self.head] + self.adam_params) == sum(p.numel() for p in all_p)

        # Contiguous flat FP32 gradient buffer for all non-head trunk parameters (1 collective per step, zero hook race)
        self.trunk_params = self.muon + self.adam_params
        trunk_numel = sum(p.numel() for p in self.trunk_params)
        self.trunk_flat_grad = torch.zeros(trunk_numel, dtype=torch.float32, device=self.head.device)
        self.trunk_grad_views = []
        off = 0
        for p in self.trunk_params:
            nm = p.numel()
            fv = self.trunk_flat_grad[off:off + nm].view_as(p)
            self.trunk_grad_views.append(fv)
            p.grad = fv
            off += nm

        self.buf = [torch.zeros_like(p) for p in self.muon]
        # Group by exact `(d_out, d_in)` so True-Axis NorMuonH row/col variance equalization is 100% batched
        self.groups = {}
        for i, p in enumerate(self.muon):
            key = (int(p.shape[0]), int(p.shape[1]))
            self.groups.setdefault(key, []).append(i)
        self.group_v = {}
        for (d_out, d_in), idx in self.groups.items():
            v_shape = (len(idx), d_out, 1) if d_out >= d_in else (len(idx), 1, d_in)
            self.group_v[(d_out, d_in)] = torch.zeros(v_shape, dtype=torch.float32, device=self.head.device)

        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        self.t = 0
        self.cum_b1_h = 1.0
        self.cum_b2_h = 1.0
        self.cum_b2_m = 1.0

        use_fused = self.head.is_cuda
        self.adam = torch.optim.AdamW(
            [
                {"params": [self.emb_param], "weight_decay": float(wd_emb)},
                {"params": self.other_adam, "weight_decay": 0.0},
            ],
            lr=0.0,
            betas=(self.b1, self.b2),
            eps=1e-12,
            fused=use_fused,
        )

        # Multi-Horizon Frobenius-Sphere SWA / BEMA accumulators (lazy-allocated on GPU/CPU)
        self.all_params = [self.head] + self.trunk_params
        self.sphere_mask = [True] + [True] * len(self.muon) + [False] * len(self.adam_params)
        self.swa_wide_sum = None
        self.swa_wide_n = 0
        self.swa_tight_sum = None
        self.swa_tight_n = 0
        self.bema_anchor = None
        self.bema_ema = None
        self.bema_n = 0
        self.final_snap = None

    @torch.no_grad()
    def zero_grads(self):
        self.trunk_flat_grad.zero_()
        for fv, p in zip(self.trunk_grad_views, self.trunk_params):
            if p.grad is not fv:
                p.grad = fv

    @torch.no_grad()
    def reset_state(self):
        for b in self.buf:
            b.zero_()
        for vb in self.group_v.values():
            vb.zero_()
        self.h_mu.zero_()
        self.h_nu.zero_()
        self.t = 0
        self.cum_b1_h = 1.0
        self.cum_b2_h = 1.0
        self.cum_b2_m = 1.0
        self.adam.state.clear()
        self.swa_wide_sum = None
        self.swa_wide_n = 0
        self.swa_tight_sum = None
        self.swa_tight_n = 0
        self.bema_anchor = None
        self.bema_ema = None
        self.bema_n = 0
        self.final_snap = None

    @torch.no_grad()
    def reduce_trunk_grads(self, use_ddp: bool, world: int):
        for fv, p in zip(self.trunk_grad_views, self.trunk_params):
            if p.grad is not fv:
                if p.grad is not None:
                    fv.copy_(p.grad)
                p.grad = fv
        if use_ddp and world > 1:
            return dist.all_reduce(self.trunk_flat_grad, op=dist.ReduceOp.AVG, async_op=True)
        return None

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        g_head_fp32: torch.Tensor,
        head_works: list,
        trunk_work,
        mom_cd_frac: float = 0.0,
    ):
        for w in head_works:
            w.wait()
        head_works.clear()

        if lr <= 0.0 and adam_lr <= 0.0:
            if trunk_work is not None:
                trunk_work.wait()
            return {"gnorm_muon": 0.0, "gnorm_head": 0.0, "gnorm_adam": 0.0}

        self.t += 1
        stats = {}

        # 1. AdamH step on `lm_head.weight` FIRST (already finished async `all_reduce` during trunk backward!)
        b2_cur = self.b2 + (0.985 - self.b2) * float(mom_cd_frac)
        self.cum_b1_h *= self.b1
        self.cum_b2_h *= b2_cur
        bc1 = max(1e-8, 1.0 - self.cum_b1_h)
        bc2 = max(1e-8, 1.0 - self.cum_b2_h)
        gh = g_head_fp32[:self.head.shape[0]]
        torch.nan_to_num_(gh, nan=0.0, posinf=1e4, neginf=-1e4)
        stats["gnorm_head"] = clip_grads_([gh], self.mgn)
        self.h_mu.lerp_(gh, 1.0 - self.b1)
        self.h_nu.mul_(b2_cur).addcmul_(gh, gh, value=1.0 - b2_cur)
        u_h = (self.h_mu / bc1) / ((self.h_nu / bc2).sqrt() + self.eps)
        self.head.copy_(norm_preserving(self.head[None], u_h[None], lr)[0])

        # 2. Wait on single flat-buffer trunk reduction, then step MuonH + AdamW
        if trunk_work is not None:
            trunk_work.wait()
        torch.nan_to_num_(self.trunk_flat_grad, nan=0.0, posinf=1e4, neginf=-1e4)

        warm_m = min(1.0, float(self.t) / 120.0)
        m_base_t = 0.85 + (self.base_m - 0.85) * warm_m
        m_cur = m_base_t - (m_base_t - 0.88) * float(mom_cd_frac)

        g_m = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_grads_(g_m, self.mgn)
        torch._foreach_mul_(self.buf, m_cur)
        torch._foreach_add_(self.buf, g_m)
        upd = torch._foreach_mul(self.buf, m_cur)
        torch._foreach_add_(upd, g_m)
        self.cum_b2_m *= self.muon_b2
        bc2_m = max(1e-8, 1.0 - self.cum_b2_m)
        v_alpha = 1.0 - self.muon_b2
        for key, idx in self.groups.items():
            d_out, d_in = key
            ps = [self.muon[i] for i in idx]
            U = torch.stack([upd[i] for i in idx])
            P = torch.stack(ps)
            O = polar_express(U)
            v_dim = -1 if d_out >= d_in else -2
            v_buf = self.group_v[key]
            v_buf.lerp_(O.square().mean(dim=v_dim, keepdim=True), v_alpha)
            O_eq = O * (v_buf / bc2_m).clamp(min=1e-12).rsqrt()
            newP = norm_preserving(P, O_eq, lr)
            torch._foreach_copy_(ps, newP.unbind(0))

        g_a = [p.grad for p in self.adam_params]
        stats["gnorm_adam"] = clip_grads_(g_a, self.mgn)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
            grp["betas"] = (self.b1, b2_cur)
        self.adam.step()
        return stats

    @torch.no_grad()
    def record_tail_sample(
        self,
        t_frac: float,
        wide_start: float,
        bema_start: float,
        tight_start: float,
        bema_decay: float,
        force: bool = False,
    ):
        if force or t_frac >= wide_start:
            if self.swa_wide_sum is None:
                self.swa_wide_sum = [p.detach().float().clone() for p in self.all_params]
                self.swa_wide_n = 1
            else:
                torch._foreach_add_(self.swa_wide_sum, self.all_params)
                self.swa_wide_n += 1

        if force or t_frac >= bema_start:
            if self.bema_anchor is None:
                self.bema_anchor = [p.detach().float().clone() for p in self.all_params]
                self.bema_ema = [p.detach().float().clone() for p in self.all_params]
                self.bema_n = 1
            else:
                torch._foreach_lerp_(self.bema_ema, self.all_params, 1.0 - float(bema_decay))
                self.bema_n += 1

        if force or t_frac >= tight_start:
            if self.swa_tight_sum is None:
                self.swa_tight_sum = [p.detach().float().clone() for p in self.all_params]
                self.swa_tight_n = 1
            else:
                torch._foreach_add_(self.swa_tight_sum, self.all_params)
                self.swa_tight_n += 1

    @torch.no_grad()
    def snapshot_final(self):
        self.final_snap = [p.detach().float().clone() for p in self.all_params]

    @torch.no_grad()
    def load_candidate(self, name: str, bema_beta: float = 0.25) -> bool:
        """Loads a candidate iterate into `self.model`, re-projecting 2D sphere matrices to exact `theta_T` radii."""
        assert self.final_snap is not None
        if name == "final":
            for p, f in zip(self.all_params, self.final_snap):
                p.copy_(f)
            return True

        if name in ("swa_tight", "blend_50_tight"):
            if self.swa_tight_sum is None or self.swa_tight_n < 2:
                return False
            inv_n = 1.0 / float(self.swa_tight_n)
            for p, s, f, is_sph in zip(self.all_params, self.swa_tight_sum, self.final_snap, self.sphere_mask):
                cand = s * inv_n
                if name == "blend_50_tight":
                    cand = 0.5 * f + 0.5 * cand
                if is_sph:
                    fn = torch.linalg.matrix_norm(f)
                    cn = torch.linalg.matrix_norm(cand).clamp(min=1e-10)
                    cand = cand * (fn / cn)
                p.copy_(cand)
            return True

        if name == "swa_wide":
            if self.swa_wide_sum is None or self.swa_wide_n < 2:
                return False
            inv_n = 1.0 / float(self.swa_wide_n)
            for p, s, f, is_sph in zip(self.all_params, self.swa_wide_sum, self.final_snap, self.sphere_mask):
                cand = s * inv_n
                if is_sph:
                    fn = torch.linalg.matrix_norm(f)
                    cn = torch.linalg.matrix_norm(cand).clamp(min=1e-10)
                    cand = cand * (fn / cn)
                p.copy_(cand)
            return True

        if name == "bema_tight":
            if self.bema_ema is None or self.bema_anchor is None or self.bema_n < 2:
                return False
            beta = float(bema_beta)
            for p, ema, anc, f, is_sph in zip(
                self.all_params, self.bema_ema, self.bema_anchor, self.final_snap, self.sphere_mask
            ):
                cand = ema + beta * (ema - anc)
                if is_sph:
                    fn = torch.linalg.matrix_norm(f)
                    cn = torch.linalg.matrix_norm(cand).clamp(min=1e-10)
                    cand = cand * (fn / cn)
                p.copy_(cand)
            return True

        return False

    @torch.no_grad()
    def free_tail_buffers(self):
        self.swa_wide_sum = None
        self.swa_tight_sum = None
        self.bema_anchor = None
        self.bema_ema = None
        self.final_snap = None


def power_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.45,
    cd_power: float = 1.5,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.65,
    anneal_min: float = 0.18,
):
    """Warmup -> Stable -> `(1 - tau)^cd_power` cooldown clearing the normalized-optimizer $O(\\eta^2)$ floor."""
    warm = min(1.0, float(step) / max(1, int(warmup_steps)))
    stable_end = max(0.0, 1.0 - float(wsd_decay))
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, float(wsd_decay))))
        decay_curve = (1.0 - cd_prog) ** float(cd_power)
        wsd_f = float(min_lr_frac) + (1.0 - float(min_lr_frac)) * decay_curve

    lr = float(peak_lr) * min(warm, wsd_f)
    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - float(anneal_min)) * a_prog
    return lr, af, cd_prog


def build_sharded_holdout_wins(
    holdout_texts: list,
    ctok: M.CopyTikTok,
    T_eval: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    smoke_mode: bool = False,
):
    """Builds fixed-shape (`T_eval`) `<eos>`-padded unseen-repo `<tool_args>` windows sharded across all DDP ranks.
    Zero `torch.compile` recompiles because every window has exact length `T_eval` (`N_local = T_eval`).
    """
    specs = []
    tot_arg_bytes = 0.0
    n_valid_docs = 0
    for text in holdout_texts:
        if not text:
            continue
        if smoke_mode and len(text) > T_eval * 12:
            tc_pos = text.find("<tool_call>")
            lo_c = max(0, tc_pos - T_eval * 4) if tc_pos >= 0 else 0
            text = text[lo_c:lo_c + T_eval * 12]
        ids_l = ctok.encode(text)
        offs_l = ctok.token_offsets(text)
        if len(ids_l) <= 16 or not offs_l:
            continue
        a_sp = tool_args_spans(text, tool_call_spans(text, assistant_spans(text)))
        a_b = span_bytes(text, a_sp)
        if a_b <= 0:
            continue
        a_m = model_output_mask(text, np.asarray(offs_l, dtype=np.int64), a_sp)
        tot_arg_bytes += float(a_b)
        n_valid_docs += 1
        S_w = max(1, T_eval // 2)
        lo_w, prev_w, n_tok_w = 0, 0, len(ids_l)
        while lo_w < n_tok_w:
            hi_w = min(lo_w + T_eval, n_tok_w)
            L_orig = hi_w - lo_w
            sf_w = max(1, prev_w - lo_w)
            wm = a_m[lo_w:hi_w]
            if L_orig > sf_w and bool(wm[sf_w:L_orig].any()):
                specs.append((sf_w, L_orig, ids_l[lo_w:hi_w], wm[sf_w:L_orig].copy()))
            if hi_w == n_tok_w:
                break
            prev_w = hi_w
            lo_w += S_w

    my_wins = []
    for sf_w, L_orig, w_ids_l, w_sm_np in specs[rank::world]:
        arr = np.full(T_eval, int(ctok.bos_id), dtype=np.int64)
        arr[:L_orig] = w_ids_l
        DP._pad_tail_2048(arr, L_orig, T_eval, int(eos_id))
        cu_np, mx, _, _ = M.doc_boundaries_and_pos_np(arr[None, :], eos_id=int(eos_id))
        ids_gpu = torch.from_numpy(arr).to(device=device, dtype=torch.long)
        cu_gpu = torch.from_numpy(cu_np).to(device=device, dtype=torch.int32)
        sm_gpu = torch.from_numpy(w_sm_np).to(device=device, dtype=torch.bool)
        my_wins.append((sf_w, L_orig, ids_gpu, cu_gpu, mx, sm_gpu))

    bytes_t = torch.tensor([tot_arg_bytes if rank == 0 else 0.0], dtype=torch.float64, device=device)
    if dist.is_initialized() and world > 1:
        dist.all_reduce(bytes_t, op=dist.ReduceOp.SUM)
    return my_wins, float(bytes_t.item()), n_valid_docs, len(specs)


@torch.no_grad()
def eval_holdout_bpb(
    model: M.HybridRelFA3Inkling,
    my_wins: list,
    total_arg_bytes: float,
    device: torch.device,
    use_ddp: bool,
    world: int,
    num_passes: int | None = None,
) -> float:
    if total_arg_bytes <= 0.0:
        return float("nan")
    was_train = model.training
    model.eval()
    ln2 = math.log(2.0)
    bits_acc = torch.zeros(1, dtype=torch.float64, device=device)
    act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_h = model.lm_head.weight.to(act_dt)
    for sf_w, L_orig, ids_gpu, cu_gpu, mx, sm_gpu in my_wins:
        h_w = model.hidden(ids_gpu, cu_gpu, mx, num_passes=num_passes)
        h_sel = h_w[sf_w - 1:L_orig - 1][sm_gpu]
        tgt_sel = ids_gpu[sf_w:L_orig][sm_gpu]
        if h_sel.shape[0] > 0:
            lg = (h_sel.to(act_dt) @ W_h.t()).float()
            bits_acc[0] += (F.cross_entropy(lg, tgt_sel, reduction="sum") / ln2).double()
    if use_ddp and world > 1:
        dist.all_reduce(bits_acc, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()
    return float(bits_acc.item() / total_arg_bytes)


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse()
    use_ddp = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    retok_tmp_dir = None
    meta_scanner = None
    loader = None
    _run_ok = False
    try:
        # 1. Pre-CUDA 64-worker fused BPE fit + retokenization + 9-cat transducer pre-tagging (`~34 s`)
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = DP.run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])

        # 2. Initialize CUDA + NCCL AFTER forked CPU workers have exited cleanly
        if use_ddp:
            ddp_timeout = datetime.timedelta(seconds=180)
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group("nccl", device_id=device, timeout=ddp_timeout)
            else:
                dist.init_process_group("gloo", timeout=ddp_timeout)
                device = torch.device("cpu")
            rank, world = dist.get_rank(), dist.get_world_size()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        if rank == 0:
            ready_flag = os.path.join(args.out, "_setup_ready.json")
            if os.path.exists(ready_flag):
                try:
                    os.unlink(ready_flag)
                except OSError:
                    pass

        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        probe_counts, w_tc_shell, w_reply, anneal_min = DP.probe_corpus_adaptation(cats_mmap, offs, args)

        # 3. Join async metadata scanner + Unseen-Repo Holdout Split + Within-Repo PPS Selection
        smoke_mode = (0 < args.max_steps <= 16) or (len(offs) < 512)
        k_val_eval = min(2, max(1, len(offs) // 32)) if smoke_mode else int(args.holdout_docs)
        if int(args.holdout_docs) <= 0:
            k_val_eval = 0

        if rank == 0:
            try:
                shard_of, n_prompts, eff_shards = DP.assign_shards_from_prompt_hashes(
                    prompt_hashes, args.stratify_shards, args.seed + 1000
                )
                raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=0.2, force_kill=False)
                meta_pending = (raw_meta is None and meta_err == "running" and meta_scanner is not None)
                if not meta_pending:
                    meta_scanner = None
                if raw_meta is not None:
                    if len(doc_indices) != len(src_offs):
                        res_full, repos_full, insts_full = raw_meta
                        idx_np = np.asarray(doc_indices, dtype=np.int64)
                        active_meta = (
                            res_full[idx_np],
                            [repos_full[int(i)] for i in idx_np],
                            [insts_full[int(i)] for i in idx_np],
                        )
                    else:
                        active_meta = raw_meta
                else:
                    active_meta = (np.full(len(offs), -1, dtype=np.int8), repo_fb_list, [""] * len(offs))

                # When `meta_scanner` is still decompressing `sessions.jsonl.gz` in background, reserve `2 * k_val_eval`
                # singleton-repo candidates into `train_excl_set` at Step 0 so `[meta-hotswap]` can filter `val_eval_docs`
                # to `resolved == 1` unseen repos without EVER adding a session that Epoch 0 could have trained on!
                k_pool_init = (2 * k_val_eval) if (meta_pending and k_val_eval > 0) else k_val_eval
                _, holdout_pool_docs, train_excl_set = DP.split_and_guard_holdout_docs(
                    offs, active_meta, prompt_hashes, 0, k_pool_init, args.seed, args.seq_len
                )
                val_eval_docs = sorted(holdout_pool_docs[:k_val_eval])
                p_inc, repo_ids, sel_stats = DP.compute_selection_plan(
                    offs, active_meta, prompt_hashes, train_excl_set,
                    T=args.seq_len,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                sel_stats["n_val_holdout"] = len(val_eval_docs)
                sel_stats["n_excl_tot"] = len(train_excl_set)
                bcast_obj = [
                    p_inc, repo_ids, shard_of, int(eff_shards),
                    val_eval_docs, holdout_pool_docs, sorted(int(x) for x in train_excl_set),
                    sel_stats, float(meta_s), meta_err, bool(meta_pending),
                ]
            except Exception as _r0_exc:
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                bcast_obj = ["failed", repr(_r0_exc)] + [None] * 9
        else:
            bcast_obj = [None] * 11

        if use_ddp:
            dist.broadcast_object_list(bcast_obj, src=0)
        if isinstance(bcast_obj[0], str) and bcast_obj[0] == "failed":
            raise RuntimeError(f"Rank-0 setup failed cleanly across all ranks: {bcast_obj[1]}")
        (
            p_inc, repo_ids, shard_of, eff_shards,
            val_eval_docs, holdout_pool_docs, train_excl_list,
            sel_stats, meta_s, meta_err, meta_pending,
        ) = bcast_obj
        train_excl_set = set(int(x) for x in train_excl_list)
        resampler = DP.GoldenEpochResampler(p_inc, repo_ids, train_excl_set, args.seed + 2026)

        def _decode_holdout_texts(doc_list):
            txts = []
            for d_idx in doc_list:
                src_i = int(doc_indices[int(d_idx)])
                s_txt, _, _ = src_dec.decode_body(src_toks, int(src_offs[src_i, 0]), int(src_offs[src_i, 1]))
                if s_txt:
                    txts.append(s_txt)
            return txts

        holdout_texts = _decode_holdout_texts(val_eval_docs)

        # 4. Constant-N_local two-stage curriculum: `16K x 16` (`N_local=32768`) -> `32K x 8` (`N_local=32768`)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if (int(args.stage_curriculum) >= 2 and T_final >= 256) or (args.stage_curriculum and T_final >= 256 and not smoke_mode):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            stages = [
                (T1, B1, float(args.stage1_end)),
                (T_final, B_final, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

        # Exact attention-area cost weights across the 12 physical layers (`5:1` sliding-1024 : full)
        layer_windows = [
            -1 if (i + 1) % 6 == 0 else int(args.sliding_window_size)
            for i in range(int(args.layers))
        ]

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return DP.pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=layer_windows,
            )

        epoch_cache = {}

        # 5. Instantiate HybridRelFA3Inkling + SurfaceEmbedding + HybridMuonH + Detached MTP + SMEM CE
        if int(args.checkpoint_loop) < 0:
            if device.type == "cuda":
                total_vram = torch.cuda.get_device_properties(device).total_memory
                ckpt_loop = bool((int(args.hidden) >= 1536) or (total_vram < (70 << 30)))
            else:
                ckpt_loop = False
        else:
            ckpt_loop = bool(args.checkpoint_loop)
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            hidden=int(args.hidden),
            inter=int(args.inter),
            layers=int(args.layers),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            rope_dim=int(args.rope_dim),
            key_shift_dim=int(args.key_shift_dim),
            recency_dim=int(args.recency_dim),
            rope_theta=float(args.rope_theta),
            d_rel=int(args.d_rel),
            rel_extent=int(args.rel_extent),
            sliding_window_size=int(args.sliding_window_size),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.num_passes),
            loop_gate_rank=int(args.loop_gate_rank),
            checkpoint_loop=bool(ckpt_loop),
            seq_len=T_final,
        )
        model = M.HybridRelFA3Inkling(mcfg).to(device)
        model.init_weights(args.seed)
        if int(args.use_surface_emb) > 0:
            srows = lexical.surface_rows(ctok.pb, tagger.canon_lut, ctok.special_tokens.values())
            model.surface_rows = srows.to(device)
            if rank == 0:
                cards = [int(torch.unique(srows[:, i]).numel()) for i in range(3)]
                print(f"[lexical] surface_rows active cardinalities={cards}", flush=True)

        _, fa3_glob = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device) if args.smem_ce else False

        attn_timings_ms = {}
        if device.type == "cuda":
            if rank == 0:
                try:
                    attn_mid, attn_mname, attn_timings_ms = M.autotune_sliding_attn(
                        device, mcfg, N_bench=max_local_toks
                    )
                except Exception as _at_exc:
                    traceback.print_exc(file=sys.stderr)
                    sys.stderr.flush()
                    attn_mid, attn_mname = M.get_sliding_attn_mode()
                    attn_timings_ms = {"err": repr(_at_exc)}
            else:
                attn_mid = 0
            attn_t = torch.tensor([int(attn_mid)], dtype=torch.int64, device=device)
            if use_ddp and world > 1:
                dist.broadcast(attn_t, src=0)
            attn_mid = int(attn_t.item())
            attn_mname = M.set_sliding_attn_mode(attn_mid)
            if rank == 0:
                print(f"[attn-autotune] mode={attn_mname} (id={attn_mid}) timings_ms={attn_timings_ms}", flush=True)
        else:
            attn_mid, attn_mname = M.get_sliding_attn_mode()

        if args.compile and device.type == "cuda":
            M.compile_blocks()

        opt = HybridMuonH(
            model,
            wd_emb=float(args.wd_emb),
            max_grad_norm=float(args.max_grad_norm),
        )

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
            device=device, world=world, alloc_wgrad=True,
        )

        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = DP.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(args.seed)
            mtp_params = list(mtp_mod.parameters())
            mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
            mtp_flat_views = []
            off_m = 0
            for p in mtp_params:
                nm = p.numel()
                fv = mtp_flat_buf[off_m:off_m + nm].view_as(p)
                mtp_flat_views.append(fv)
                p.grad = fv
                off_m += nm

            def _make_mtp_opt():
                return torch.optim.AdamW(
                    mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                    fused=(device.type == "cuda"),
                )

            mtp_opt = _make_mtp_opt()
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
                device=device, world=1, alloc_wgrad=False,
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        # Pre-build sharded unseen-repo `<tool_args>` holdout windows (`N = T_final` fixed shape)
        holdout_wins, holdout_arg_bytes, n_holdout_valid, n_holdout_wins = build_sharded_holdout_wins(
            holdout_texts, ctok, T_final, ctok.eos_id, device, rank, world, smoke_mode=smoke_mode
        )

        # 6. 10-Category proper-scoring loss LUTs + HomoConj-CE LUTs
        orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_src_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0],
            dtype=torch.float32, device=device,
        )
        w_synth_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, orphan_w],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.20, 0.50, 1.15, 0.95, 0.25, 0.70],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [False, False, False, False, False, False, True, True, False, True],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = bool(tagger.conj_stats.get("n_train_conj", 0) > 0 and args.beta_conj_max > 0.0)
        args_stats_out = [None, None]
        head_works = []

        # Width-scaled MuonH / AdamH / AdamW peak LRs (`512` reference width from Inkling 2 Mini)
        base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(args.lr_mult)
        peak_lr = 0.020 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
        act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

        def compute_aux_schedules(t_frac: float, af_cur: float):
            if t_frac <= args.anneal_start:
                af_dead, af_src = 1.0, 1.0
            else:
                a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

            # Converge synth/copy weights to exact proper-scoring `w_args` by `stage2_end` (`0.75`)
            p_cal = min(1.0, max(0.0, (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
            stg12_scale = 1.0 - p_cal

            beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

        def run_step(batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float, t_frac_cur: float):
            ids, cu, mx, _pos_ids, _doc_keep, tgt, cat_tgt, valid = batch_tuple
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur, af_cur)

            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            w_tot = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_tgt = torch.where(use_conj, raw_phi, -1)
            else:
                conj_tgt = None

            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
            idx2 = idx3 = w2_sel = w3_sel = None
            w2_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_sum = torch.zeros((), dtype=torch.float32, device=device)
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap, N_loc - 1)
                    w2_sel, idx2 = torch.topk(w2_cand, k=k2, largest=True, sorted=False)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    w3_sel, idx3 = torch.topk(w3_cand, k=k3, largest=True, sorted=False)
                    w3_sum = w3_sel.sum()

            w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
            w_work = (
                dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True)
                if (use_ddp and world > 1)
                else None
            )

            opt.zero_grads()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()

            h = model.hidden(ids, cu, mx)
            if h.dtype != act_dt:
                h = h.to(act_dt)
            W_act = model.lm_head.weight.detach().to(act_dt)

            loss_main = CK.FusedDenseBF16CE.apply(
                h, W_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, None, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True,
            )

            total_loss = loss_main
            if mtp_active:
                emb_det = model.embed_tokens(tgt).detach().to(h.dtype)
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = emb_det.index_select(0, idx2)
                    z2 = mtp_mod.head2(h2_in, e1_2).to(act_dt)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_act, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False,
                    )
                    total_loss = total_loss + lam2_cur * loss2
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = emb_det.index_select(0, idx3)
                    e2_3 = emb_det.index_select(0, idx3 + 1)
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3).to(act_dt)
                    tgt3 = tgt.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_act, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False,
                    )
                    total_loss = total_loss + lam3_cur * loss3

            total_loss.backward()

            trunk_work = opt.reduce_trunk_grads(use_ddp, world)
            mtp_work = None
            if mtp_active and use_ddp and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            st = opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32, head_works, trunk_work, mom_cd_frac=mom_cd_cur)

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

            return loss_main, st

        # 7. Unclocked compile/kernel/allocator warmup at exact `N_local` shape (`lr=0.0` + peak-VRAM guard + restore)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        n_warm = 2 if (args.compile and device.type == "cuda") else 1
        warm_loader = DP.StageLoader(
            toks, cats_mmap, stages[0][0], stages[0][1], rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )
        warm_batches = [warm_loader.next(device) for _ in range(n_warm)]
        warm_loader.stop()

        need_ckpt_fallback = False
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            total_vram = torch.cuda.get_device_properties(device).total_memory
        else:
            total_vram = 0
        try:
            for b_warm in warm_batches:
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.05)
        except RuntimeError as exc:
            is_oom = device.type == "cuda" and ("out of memory" in str(exc).lower())
            if is_oom and not ckpt_loop and int(args.checkpoint_loop) <= 0:
                need_ckpt_fallback = True
                traceback.clear_frames(exc.__traceback__)
                del exc
                gc.collect()
                opt.zero_grads()
                torch.cuda.empty_cache()
            else:
                raise

        if device.type == "cuda":
            peak_bytes = int(torch.cuda.max_memory_allocated(device))
            fb_flag = 1 if (not ckpt_loop and (need_ckpt_fallback or peak_bytes > int(0.84 * total_vram))) else 0
            fb_t = torch.tensor([fb_flag, peak_bytes], dtype=torch.int64, device=device)
            if use_ddp and world > 1:
                dist.all_reduce(fb_t, op=dist.ReduceOp.MAX)
            peak_gb = float(fb_t[1].item()) / (1 << 30)
            total_gb = float(total_vram) / (1 << 30)
            if int(fb_t[0].item()) > 0:
                ckpt_loop = True
                mcfg["checkpoint_loop"] = True
                model.c["checkpoint_loop"] = True
                gc.collect()
                opt.zero_grads()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                if rank == 0:
                    print(f"[warmup] peak_vram={peak_gb:.2f}GiB/{total_gb:.2f}GiB -> enabling checkpoint_loop=True", flush=True)
                for b_warm in warm_batches:
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.05)
                peak_after = torch.tensor([int(torch.cuda.max_memory_allocated(device))], dtype=torch.int64, device=device)
                if use_ddp and world > 1:
                    dist.all_reduce(peak_after, op=dist.ReduceOp.MAX)
                peak_gb = float(peak_after[0].item()) / (1 << 30)
            if rank == 0:
                print(f"[warmup] ckpt_loop={ckpt_loop} peak_vram={peak_gb:.2f}GiB/{total_gb:.2f}GiB", flush=True)
        del warm_batches

        if len(holdout_wins) > 0 and device.type == "cuda":
            _ = eval_holdout_bpb(model, holdout_wins[:1], max(1.0, holdout_arg_bytes), device, False, 1)

        model.load_state_dict(init_sd)
        del init_sd
        if use_mtp and init_mtp_sd is not None:
            mtp_mod.load_state_dict(init_mtp_sd)
            del init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
        opt.reset_state()
        opt.zero_grads()

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        loader = DP.StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )
        next_batch = loader.next(device)

        pcounts = model.param_counts()
        if rank == 0:
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s ({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, "
                f"{retok_stats['total_toks']/1e9:.3f}B toks) meta={meta_s:.1f}s(err={meta_err}) "
                f"V={ctok.vocab_size} params={pcounts['total_params']/1e6:.2f}M "
                f"(non_emb={pcounts['non_embed_params']/1e6:.2f}M, logical_non_emb={pcounts['logical_non_embed_activations']/1e6:.2f}M, "
                f"+mtp={n_mtp_p/1e6:.2f}M) FA3_glob={fa3_glob} triton={M._HAS_TRITON} smem_ce={smem_ok} "
                f"ckpt_loop={ckpt_loop} holdout=(docs={n_holdout_valid},wins={n_holdout_wins},bytes={int(holdout_arg_bytes)}) "
                f"stages={stages} sel={sel_stats}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        wall_so_far = time.perf_counter() - t_wall0
        tw_t = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_so_far = float(tw_t.item())

        if args.target_train_wall > 0.0:
            budget_s = min(raw_budget_s, max(20.0, float(args.target_train_wall) - wall_so_far - 7.0))
        else:
            budget_s = raw_budget_s if math.isfinite(raw_budget_s) else 720.0

        if rank == 0:
            print(
                f"[clock] wall_so_far={wall_so_far:.1f}s raw_budget={raw_budget_s:.1f}s "
                f"target_train_wall={args.target_train_wall:.1f}s loop_wall_budget={budget_s:.1f}s "
                f"peak_lr={peak_lr:.5f} peak_adam_lr={peak_adam_lr:.5f}",
                flush=True,
            )

        # 8. Clocked Speedrun Training Loop + Equal-Token Unseen-Repo Milestone Curve
        step = 0
        stage_steps = 0
        stage_start_s = 0.0
        elapsed_s = 0.0
        loop_wall_s = 0.0
        total_tokens_seen = 0
        stage_log = []
        curve_log = []
        milestones_tok = [
            1, 200_000_000, 400_000_000, 667_000_000, 900_000_000,
            1_300_000_000, 1_800_000_000, 2_400_000_000, 3_000_000_000,
            3_600_000_000, 4_200_000_000, 5_000_000_000,
        ]
        if smoke_mode:
            milestones_tok = [1]
            milestones_steps = set()
        else:
            milestones_steps = {3349, 4959}
        next_ms_idx = 0
        wall_15m_logged = smoke_mode or (float(args.target_train_wall) <= 950.0)
        t_loop0 = time.perf_counter()

        while True:
            if args.max_steps > 0 and step >= args.max_steps:
                break

            step += 1
            stage_steps += 1
            if args.max_steps > 0 and smoke_mode:
                t_frac = min(1.0, float(step - 1) / max(1.0, float(args.max_steps)))
            else:
                t_frac = min(1.0, loop_wall_s / max(1.0, budget_s))

            lr_cur, af_cur, mom_cd_cur = power_wsd_schedule(
                step, t_frac, peak_lr,
                warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay,
                cd_power=args.cd_power,
                min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start,
                anneal_min=args.anneal_min,
            )
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

            cur_batch = next_batch
            clock.start()
            loss_main, st = run_step(cur_batch, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, t_frac)
            if args.swa_enable:
                force_tail = smoke_mode
                if force_tail or (t_frac >= args.swa_wide_start and (step % max(1, int(args.swa_every)) == 0)):
                    opt.record_tail_sample(
                        t_frac,
                        wide_start=float(args.swa_wide_start),
                        bema_start=float(args.bema_start),
                        tight_start=float(args.swa_tight_start),
                        bema_decay=float(args.bema_decay),
                        force=force_tail,
                    )
            keep_going = clock.stop()

            total_tokens_seen += cur_T * cur_B
            lw_now = time.perf_counter() - t_loop0
            ck_now = float(clock.total()) if rank == 0 else lw_now
            el_t = torch.tensor([ck_now, lw_now], dtype=torch.float32, device=device)
            if use_ddp and world > 1:
                dist.broadcast(el_t, src=0)
            elapsed_s = float(el_t[0].item())
            loop_wall_s = float(el_t[1].item())

            if step == 1 or step % max(1, int(args.log_every)) == 0:
                a_nll, a_cnt = args_stats_out
                ta_bpb = float((a_nll / a_cnt.clamp(min=1.0)).item() / math.log(2.0)) if a_nll is not None else float("nan")
                gm_v = float(st["gnorm_muon"].item()) if torch.is_tensor(st["gnorm_muon"]) else float(st["gnorm_muon"])
                gh_v = float(st["gnorm_head"].item()) if torch.is_tensor(st["gnorm_head"]) else float(st["gnorm_head"])
                if rank == 0:
                    tok_s = total_tokens_seen / max(1e-3, elapsed_s)
                    print(
                        f"[step {step:4d}] clk={elapsed_s:6.1f}s lw={loop_wall_s:6.1f}s ({t_frac*100:4.1f}%) toks={total_tokens_seen/1e6:6.1f}M "
                        f"({tok_s/1e3:5.1f}k tok/s) loss={float(loss_main.item()):.4f} train_ta_bpb={ta_bpb:.4f} "
                        f"lr={lr_cur:.5f} gM={gm_v:.2f} gH={gh_v:.2f}",
                        flush=True,
                    )

            # Non-blocking DDP `[meta-hotswap]` once `pyarrow` finishes `sessions.jsonl.gz` (~82s, outside `clock`)
            if meta_pending and (step % 25 == 0):
                ms_code = 0
                hs_payload = [None] * 6
                if rank == 0 and meta_scanner is not None:
                    try:
                        over_meta_cap = (time.perf_counter() - t_wall0) > (float(args.meta_timeout_s) + 15.0)
                        raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.0, force_kill=over_meta_cap)
                        if raw_m2 is not None:
                            meta_scanner = None
                            ms_code = 1
                            if len(doc_indices) != len(src_offs):
                                rf2, repf2, inf2 = raw_m2
                                idx_np = np.asarray(doc_indices, dtype=np.int64)
                                act_m2 = (rf2[idx_np], [repf2[int(i)] for i in idx_np], [inf2[int(i)] for i in idx_np])
                            else:
                                act_m2 = raw_m2
                            res2, repos2, _ = act_m2
                            rc2 = {}
                            for r_str in repos2:
                                if r_str:
                                    rc2[r_str] = rc2.get(r_str, 0) + 1
                            # Strict subset of `holdout_pool_docs` (already in `train_excl_set` since Step 0 -> 0 leakage!),
                            # filtered to `resolved == 1` singleton repos ("successful trajectories").
                            res1_cands = [
                                int(d) for d in holdout_pool_docs
                                if int(res2[int(d)]) == 1 and (not repos2[int(d)] or rc2.get(repos2[int(d)], 0) <= 6)
                            ]
                            if len(res1_cands) >= max(4, k_val_eval // 2):
                                val_new = sorted(res1_cands[:k_val_eval])
                            else:
                                _, val_new, _ = DP.split_and_guard_holdout_docs(
                                    offs, act_m2, prompt_hashes, 0, k_val_eval, args.seed, args.seq_len,
                                    prev_fit=[], prev_val=val_eval_docs,
                                )
                            _, _, extra_excl2 = DP.split_and_guard_holdout_docs(
                                offs, act_m2, prompt_hashes, 0, len(val_new), args.seed, args.seq_len,
                                prev_fit=[], prev_val=val_new,
                            )
                            excl_union = set(train_excl_set) | set(extra_excl2)
                            p_inc2, repo_ids2, sel_stats2 = DP.compute_selection_plan(
                                offs, act_m2, prompt_hashes, excl_union,
                                T=args.seq_len,
                                one_win_per_sess=bool(args.one_win_per_sess),
                                tier_a_frac=args.tier_a_frac,
                                repo_alpha=args.repo_alpha,
                                res0_rel=args.res0_rel,
                                dup_rel=args.dup_rel,
                            )
                            sel_stats2["n_val_holdout"] = len(val_new)
                            sel_stats2["n_val_res1"] = sum(1 for d in val_new if int(res2[int(d)]) == 1)
                            sel_stats2["n_excl_tot"] = len(excl_union)
                            hs_payload = [
                                p_inc2, repo_ids2, val_new,
                                sorted(int(x) for x in excl_union), sel_stats2, round(float(meta_s2), 2),
                            ]
                        elif meta_err2 != "running":
                            meta_scanner = None
                            ms_code = -1
                            hs_payload = [None, None, None, None, None, str(meta_err2)]
                    except Exception as exc_hs:
                        meta_scanner = None
                        ms_code = -1
                        hs_payload = [None, None, None, None, None, f"exc:{exc_hs}"]

                ms_t = torch.tensor([ms_code], dtype=torch.int32, device=device)
                if use_ddp and world > 1:
                    dist.broadcast(ms_t, src=0)
                ms_code = int(ms_t.item())
                if ms_code != 0:
                    meta_pending = False
                    if use_ddp and world > 1:
                        dist.broadcast_object_list(hs_payload, src=0)
                    if ms_code == 1:
                        t_hs0 = time.perf_counter()
                        p_inc, repo_ids, val_eval_docs, excl_list2, sel_stats, meta_s = hs_payload
                        train_excl_set = set(int(x) for x in excl_list2)
                        resampler.update(p_inc, repo_ids, train_excl_set, args.seed + 2026)
                        cur_ep_key = (cur_T, loader._cur_ep) if loader is not None else None
                        for k_ec in list(epoch_cache.keys()):
                            if k_ec != cur_ep_key:
                                epoch_cache.pop(k_ec, None)
                        if val_eval_docs:
                            holdout_texts = _decode_holdout_texts(val_eval_docs)
                            holdout_wins, holdout_arg_bytes, n_holdout_valid, n_holdout_wins = build_sharded_holdout_wins(
                                holdout_texts, ctok, T_final, ctok.eos_id, device, rank, world, smoke_mode=smoke_mode
                            )
                        lw_hs = time.perf_counter() - t_loop0
                        lwh_t = torch.tensor([lw_hs], dtype=torch.float32, device=device)
                        if use_ddp and world > 1:
                            dist.broadcast(lwh_t, src=0)
                        loop_wall_s = float(lwh_t.item())
                        if rank == 0:
                            print(
                                f"[meta-hotswap] step={step} meta_scan={meta_s}s swap={time.perf_counter()-t_hs0:.2f}s "
                                f"holdout=(docs={n_holdout_valid},wins={n_holdout_wins},bytes={int(holdout_arg_bytes)}) "
                                f"sel={sel_stats}",
                                flush=True,
                            )
                    elif rank == 0:
                        print(f"[meta-hotswap] step={step} fallback(err={hs_payload[5]})", flush=True)

            # Equal-step (`3,349` & `4,959`), equal-token & equal-15m-wall unseen-repo AgenticBPB curve check (outside `clock`, <0.15s)
            hit_tok_ms = (next_ms_idx < len(milestones_tok) and total_tokens_seen >= milestones_tok[next_ms_idx])
            hit_wall_15m = (not wall_15m_logged) and ((time.perf_counter() - t_wall0) >= 775.0)
            hit_eq_step = (step in milestones_steps)
            if (hit_tok_ms or hit_wall_15m or hit_eq_step) and holdout_arg_bytes > 0:
                ms_target = None
                if hit_tok_ms:
                    while next_ms_idx < len(milestones_tok) and total_tokens_seen >= milestones_tok[next_ms_idx]:
                        ms_target = milestones_tok[next_ms_idx]
                        next_ms_idx += 1
                if hit_wall_15m:
                    wall_15m_logged = True
                if hit_eq_step:
                    milestones_steps.discard(step)
                ms_bpb = eval_holdout_bpb(model, holdout_wins, holdout_arg_bytes, device, use_ddp, world)
                lw_after_ms = time.perf_counter() - t_loop0
                lwm_t = torch.tensor([lw_after_ms], dtype=torch.float32, device=device)
                if use_ddp and world > 1:
                    dist.broadcast(lwm_t, src=0)
                loop_wall_s = float(lwm_t.item())
                rec_ms = {
                    "step": int(step),
                    "tokens": int(total_tokens_seen),
                    "milestone_tokens": int(ms_target) if ms_target is not None else None,
                    "equal_step": int(step) if hit_eq_step else None,
                    "equal_15m_wall": bool(hit_wall_15m),
                    "clock_s": round(elapsed_s, 2),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "holdout_bpb_tool_args": round(ms_bpb, 6),
                }
                curve_log.append(rec_ms)
                if rank == 0:
                    tags = []
                    if hit_tok_ms:
                        tags.append("curve")
                    if hit_eq_step:
                        tags.append(f"eq_step_{step}")
                    if hit_wall_15m:
                        tags.append("15m_wall")
                    tag_ms = "+".join(tags) if tags else "curve"
                    print(
                        f"[{tag_ms}] step={step} toks={total_tokens_seen/1e6:.1f}M "
                        f"clock={elapsed_s:.1f}s wall={rec_ms['wall_s']:.1f}s holdout_ta_bpb={ms_bpb:.5f}",
                        flush=True,
                    )

            if (not keep_going) or (loop_wall_s >= budget_s):
                break

            t_frac_next = (
                float(step) / max(1.0, float(args.max_steps))
                if (args.max_steps > 0 and smoke_mode)
                else (loop_wall_s / max(1.0, budget_s))
            )
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                ep_next, frac_next = loader.cursor_state(stage_steps)
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1,
                    "T": cur_T,
                    "B": cur_B,
                    "steps": stage_steps,
                    "end_s": round(elapsed_s, 2),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                    "handoff": [int(ep_next), round(float(frac_next), 4)],
                })
                loader.stop()
                cur_stage_idx += 1
                cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                stage_steps = 0
                stage_start_s = elapsed_s
                loader = DP.StageLoader(
                    toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=ep_next, start_frac=frac_next,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                )
                if rank == 0:
                    print(
                        f"[stage-> {cur_stage_idx+1}] t={elapsed_s:.2f}s step={step} -> T={cur_T} B={cur_B} "
                        f"(cursor ep={ep_next}, frac={frac_next:.3f})",
                        flush=True,
                    )

            next_batch = loader.next(device)

        # Ensure final iterate is also recorded into tail buffers if near end
        if args.swa_enable:
            opt.record_tail_sample(
                1.0,
                wide_start=float(args.swa_wide_start),
                bema_start=float(args.bema_start),
                tight_start=float(args.swa_tight_start),
                bema_decay=float(args.bema_decay),
                force=smoke_mode,
            )

        loader.stop()
        loader = None
        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        # 9. Multi-Horizon Frobenius-Sphere SWA / BEMA Selection on Unseen-Repo Holdout (with hard wall-time deadline)
        post_deadline_s = raw_budget_s - 300.0 if math.isfinite(raw_budget_s) else float("inf")
        if args.target_train_wall > 0.0:
            post_deadline_s = min(post_deadline_s, float(args.target_train_wall) + 60.0)

        def _can_run_post_eval() -> bool:
            ok = 1 if ((time.perf_counter() - t_wall0) < post_deadline_s or smoke_mode) else 0
            if use_ddp and world > 1:
                ok_t = torch.tensor([ok], dtype=torch.int32, device=device)
                dist.broadcast(ok_t, src=0)
                ok = int(ok_t.item())
            return bool(ok)

        model.eval()
        swa_info = {
            "enabled": bool(args.swa_enable),
            "wide_n": int(opt.swa_wide_n),
            "tight_n": int(opt.swa_tight_n),
            "bema_n": int(opt.bema_n),
            "chosen": "final",
            "scores": {},
        }
        if args.swa_enable and holdout_arg_bytes > 0 and _can_run_post_eval():
            t_swa0 = time.perf_counter()
            opt.snapshot_final()
            cand_names = ("final", "blend_50_tight", "swa_tight", "swa_wide", "bema_tight")
            best_name = "final"
            best_bpb = float("inf")
            final_bpb = float("inf")
            for cname in cand_names:
                if cname != "final" and not _can_run_post_eval():
                    break
                if opt.load_candidate(cname, bema_beta=float(args.bema_beta)):
                    cbpb = eval_holdout_bpb(model, holdout_wins, holdout_arg_bytes, device, use_ddp, world)
                    swa_info["scores"][cname] = round(cbpb, 6)
                    if cname == "final":
                        final_bpb = cbpb
                        best_bpb = cbpb
                    elif math.isfinite(cbpb) and cbpb < best_bpb - 1e-5:
                        best_bpb = cbpb
                        best_name = cname
            opt.load_candidate(best_name, bema_beta=float(args.bema_beta))
            swa_info["chosen"] = best_name
            swa_info["gain_vs_final"] = round(final_bpb - best_bpb, 6) if math.isfinite(final_bpb) else 0.0
            swa_info["eval_s"] = round(time.perf_counter() - t_swa0, 2)
            if rank == 0:
                print(f"[swa_bema] chosen={best_name} gain={swa_info['gain_vs_final']:+.5f} scores={swa_info['scores']} ({swa_info['eval_s']:.2f}s)", flush=True)
        opt.free_tail_buffers()

        # 10. Looped-Depth Diagnostic Curve (`num_passes in {1, 2, 3, 4}`) on Unseen-Repo Holdout
        loop_pass_curve = {}
        if holdout_arg_bytes > 0 and _can_run_post_eval():
            t_lp0 = time.perf_counter()
            pass_grid = (1, int(mcfg["loop_num_passes"])) if smoke_mode else (1, 2, 3, 4)
            for np_i in pass_grid:
                if not _can_run_post_eval():
                    break
                pbpb = eval_holdout_bpb(model, holdout_wins, holdout_arg_bytes, device, use_ddp, world, num_passes=np_i)
                loop_pass_curve[str(np_i)] = round(pbpb, 6)
            if rank == 0:
                print(
                    f"[loop_passes] holdout_ta_bpb={loop_pass_curve} "
                    f"(saved num_passes={mcfg['loop_num_passes']}, {time.perf_counter()-t_lp0:.2f}s)",
                    flush=True,
                )

        # 11. Fold compile-away SurfaceEmbedding, synchronize & tear down DDP BEFORE rank-0 checkpoint disk write
        model.fold_surface_rows()
        del toks, cats_mmap
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()

        total_wall_s = time.perf_counter() - t_wall0
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            cfg_out = {
                "model": mcfg,
                "tokenizer_path": tok_src_path,
                "custom_tokenizer": "custom_tok.json",
                "sliding_attn_mode_id": int(attn_mid),
                "sliding_attn_mode": str(attn_mname),
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            train_meta = {
                "arch": "HybridRelFA3Inkling",
                "seed": int(args.seed),
                "steps": int(step),
                "tokens_seen": int(total_tokens_seen),
                "clock_seconds": round(elapsed_s, 3),
                "train_wall_seconds": round(total_wall_s, 3),
                "param_counts": pcounts,
                "fa3_global": bool(fa3_glob),
                "sliding_attn_mode": str(attn_mname),
                "sliding_attn_timings_ms": attn_timings_ms,
                "smem_ce": bool(smem_ok),
                "stage_log": stage_log,
                "curve_log": curve_log,
                "swa_bema": swa_info,
                "loop_pass_curve": loop_pass_curve,
                "selection_stats": sel_stats,
            }
            with open(os.path.join(args.out, "train_meta.json"), "w", encoding="utf-8") as f:
                json.dump(train_meta, f, indent=2)
            print(
                f"[done] steps={step} toks={total_tokens_seen/1e6:.1f}M clock={elapsed_s:.2f}s "
                f"wall={total_wall_s:.2f}s out={args.out}",
                flush=True,
            )

        _run_ok = True
    finally:
        if loader is not None:
            try:
                loader.stop()
            except Exception:
                pass
        if meta_scanner is not None:
            try:
                meta_scanner.close()
            except Exception:
                pass
        if device.type == "cuda" if "device" in locals() else False:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        if use_ddp and dist.is_initialized() and _run_ok:
            try:
                dist.barrier()
            except Exception:
                pass
        DP._cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    _run_main()
