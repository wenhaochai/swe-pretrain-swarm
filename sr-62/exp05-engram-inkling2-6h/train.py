"""Pure-Trunk Engram-Inkling-2 Trainer (`[C][30m]` single model & `[C][unlimited]` K=2 ensemble).

100% Rule-1 compliant static causal LM (`test_time_adaptation = False`, ZERO pointer/copy-mixer/TTT):
  - Architecture: Looped 3x Inkling 2 Mini (`12L [3+3x6+3 = 24 visits], D=1024, I=3072, H=16, KV=4`)
    + Dual-Site O(1) Conditional CausalEngram at Prelude L1 & Coda L10 (toggleable via `--engram 0|1`)
    + Compile-away 4-view `SurfaceEmbedding` (folded bit-exactly pre-SWA/export).
  - Data (Group B + D): 5-field `AsyncMetadataScanner`, repo-stratified `CopyTikTok` (`PAT_TRUE_SYM`, V=32768),
    token-balanced parallel retok (`os.copy_file_range`), `AtomicThinkMixin` fast 9-cat pretagger (`sr-56`),
    `TM-SARS` stratified PPS (`sr-43`) + `(epoch % 2)` twin rotation (`sr-42`), jittered multi-window packing
    (`ctx_warmup=256`, `sr-44`), exact 5:1 attention-area work-matched `StageLoader`.
  - Loss & Optim: Streaming zero-one-hot `IndexedChunkedCE` (`sr-53`, 268 MB peak grad buffer), detached
    training-only `TF-MTP-2`, `EngramMuonH` (`MuonH` + `AdamH` with `beta2: 0.95->0.985` + fused `AdamW`
    `wd_emb=0.05, wd_engram=0.16, lr_engram=1.5x`), `1 - sqrt` D2Z WSD cooldown, annealed dropout,
    Multi-Horizon Frobenius-Spherical SWA + BEMA gated on strictly unseen-repo `val_res1` (+ `train_res1` mem-gap).
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import datetime
import gc
import json
import math
import shutil
import sys
import time
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

try:
    from nanotb import clock
except Exception:
    clock = None

import data_pipeline as DP
import lexical
import model as M

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # Topology (Model A / 6h Flagship defaults: [C][unlimited] K=2 Cross-Topology Engram-Inkling-2)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1280)
    ap.add_argument("--inter", type=int, default=3584)
    ap.add_argument("--heads", type=int, default=20)
    ap.add_argument("--kv_heads", type=int, default=5)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_passes", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--engram", type=int, default=1, help="1 = Dual-Site CausalEngram ON; 0 = exact ablation OFF")
    ap.add_argument("--engram_layers", type=str, default="1,10")
    ap.add_argument("--engram_table_size", type=int, default=65537)
    ap.add_argument("--engram_heads", type=int, default=4)
    ap.add_argument("--engram_head_dim", type=int, default=128)
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--grad_ckpt", type=int, default=0)
    ap.add_argument("--grad_ckpt_mode", type=str, default="auto", choices=["auto", "off", "loop", "all"])
    # Ensemble mode (`--ensemble_k 2` for 6h flagship: M0=12L/24v Eng(1,10) + M1=15L/27v Eng(2,13))
    ap.add_argument("--ensemble_k", type=int, default=2)
    ap.add_argument("--model_b_layers", type=int, default=15)
    ap.add_argument("--model_b_inter", type=int, default=3584)
    ap.add_argument("--model_b_loop_passes", type=int, default=3)
    ap.add_argument("--model_b_engram_layers", type=str, default="2,13")
    ap.add_argument("--model_b_seed_delta", type=int, default=137)
    # Data / tokenizer / TM-SARS
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2400)
    ap.add_argument("--tok_fit_max_mb", type=float, default=44.0)
    ap.add_argument("--retok_max_s", type=float, default=600.0)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    ap.add_argument("--val_docs", type=int, default=32)
    ap.add_argument("--tier_a_frac", type=float, default=0.85)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.30)
    ap.add_argument("--dup_rel", type=float, default=0.25)
    ap.add_argument("--ctx_warmup", type=int, default=256)
    ap.add_argument("--work_match_block", type=int, default=64)
    # Optimization & Schedule
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr_muon", type=float, default=0.012)
    ap.add_argument("--lr_adam", type=float, default=0.004)
    ap.add_argument("--engram_lr_mult", type=float, default=1.5)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--wd_emb", type=float, default=0.0)
    ap.add_argument("--wd_engram", type=float, default=0.16)
    ap.add_argument("--pmi_rank", type=int, default=320, help="Directed +1 Positive-PMI SVD init rank (<= D//4)")
    ap.add_argument("--fball_final_scale", type=float, default=0.85, help="LR-integral Frobenius-Ball Muon final scale (1.0=off)")
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2_start", type=float, default=0.95)
    ap.add_argument("--beta2_end", type=float, default=0.985)
    ap.add_argument("--muon_mom_start", type=float, default=0.95)
    ap.add_argument("--muon_mom_end", type=float, default=0.90)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--warmup_steps", type=int, default=60)
    ap.add_argument("--wsd_decay", type=float, default=0.25)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--emb_drop", type=float, default=0.10)
    ap.add_argument("--mlp_drop", type=float, default=0.04)
    ap.add_argument("--engram_drop", type=float, default=0.16)
    # 9-category loss weights (multi-epoch context-balanced a4 per sr-69 #df2935f + sr-62 7-pass 2-seed ablation)
    ap.add_argument("--w_tool", type=float, default=0.40)
    ap.add_argument("--w_sys", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.60)
    ap.add_argument("--w_think", type=float, default=0.60)
    ap.add_argument("--w_reply", type=float, default=0.60)
    ap.add_argument("--w_tc_shell", type=float, default=0.75)
    ap.add_argument("--w_args_synth", type=float, default=1.20)
    ap.add_argument("--w_args_copy", type=float, default=1.08)
    ap.add_argument("--w_copy_src", type=float, default=0.55)
    ap.add_argument("--anneal_start", type=float, default=0.72)
    ap.add_argument("--w_ctx_min", type=float, default=0.80)
    ap.add_argument("--conf_penalty_beta", type=float, default=0.0, help="Optional Reverse-KL -beta*H(p) penalty (default OFF with PMI+FBall per sr-57 #1ef4f49)")
    ap.add_argument("--ctx_blank_p", type=float, default=0.0, help="Optional copy-safe context blanking prob (default OFF with PMI+FBall per sr-57 #1ef4f49)")
    ap.add_argument("--mtp2_weight", type=float, default=0.08)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--ce_chunk", type=int, default=4096)
    # SWA / BEMA / wall-clock / debug
    ap.add_argument("--swa_every", type=int, default=20)
    ap.add_argument("--score_reserve_s", type=float, default=540.0)
    ap.add_argument("--val_reserve_s", type=float, default=70.0)
    ap.add_argument("--target_total_wall", type=float, default=0.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=25)
    return ap.parse_args()


# ------------------------------------------------ Streaming Zero-One-Hot IndexedChunkedCE (`sr-53@6210547` + optional `sr-40` ConfPenalty-CE)
def _ce_chunk_grad(
    h_c: torch.Tensor,
    W: torch.Tensor,
    tgt_c: torch.Tensor,
    w_c: torch.Tensor,
    inv_n: torch.Tensor,
    conf_beta_t: torch.Tensor | None = None,
):
    logits = (h_c @ W.t()).float()
    lse = torch.logsumexp(logits, -1)
    tl = logits.gather(1, tgt_c[:, None]).squeeze(1)
    logits.sub_(lse[:, None])  # in-place log_p: zero extra [chunk, V] allocation
    p = torch.exp(logits)
    if conf_beta_t is not None:
        neg_ent = (p * logits).sum(dim=-1)  # -H(p_i) <= 0
        loss_c = ((lse - tl + conf_beta_t * neg_ent) * w_c).sum()
        # d/dz [-log p_y - beta * H(p)] = p * (1 + beta * (log_p + H(p))) - 1_y
        logits.sub_(neg_ent[:, None]).mul_(conf_beta_t).add_(1.0)
        p.mul_(logits)
    else:
        loss_c = ((lse - tl) * w_c).sum()
    # Zero one-hot allocation (`sr-53/inkling-indexed-ce@6210547`): scatter -1 at target index
    p.scatter_add_(1, tgt_c[:, None], torch.full((tgt_c.shape[0], 1), -1.0, dtype=p.dtype, device=p.device))
    g_c = (p * (w_c * inv_n)[:, None]).to(torch.bfloat16)
    return loss_c, g_c


_CE_CHUNK_FN = _ce_chunk_grad


class IndexedChunkedCE(torch.autograd.Function):
    """Streaming zero-one-hot chunked cross-entropy with optional Reverse-KL confidence penalty (268 MB peak grad buffer)."""

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out, conf_beta_t=None):
        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        gW_acc = torch.zeros_like(W32)
        gh = torch.empty_like(h)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        N = h.shape[0]
        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            h_c = h[i:j]
            loss_c, g_c = _CE_CHUNK_FN(h_c, W, tgt[i:j], w[i:j], inv_n, conf_beta_t)
            loss += loss_c
            gW_acc.add_((g_c.t() @ h_c).float())
            gh[i:j] = g_c @ W
        gW_out.copy_(gW_acc)
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None, None


# --------------------------------------------------------------- Detached Training-Only TF-MTP-2 Head
class TFMTP2Head(nn.Module):
    """Training-only teacher-forced t+2 auxiliary head (0 inference params/FLOPs, dropped at export)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.norm_h = nn.Parameter(torch.ones(hidden))
        self.norm_e = nn.Parameter(torch.ones(hidden))
        self.proj = nn.Linear(2 * hidden, hidden, bias=False)
        self.out_norm = nn.Parameter(torch.ones(hidden))
        self.eps = eps
        with torch.no_grad():
            nn.init.normal_(self.proj.weight, std=1.0 / math.sqrt(2.0 * hidden))

    def forward(
        self,
        h: torch.Tensor,
        tgt: torch.Tensor,
        cat: torch.Tensor,
        valid: torch.Tensor,
        embed_fn,
        lm_head_w: torch.Tensor,
        cap: int = 3072,
    ) -> torch.Tensor:
        N = h.shape[0]
        if N < 3 or cap <= 0:
            return h.new_zeros((), dtype=torch.float32)
        # Position `t` predicts `t+2` (i.e. `tgt[t+1]`) conditioned on `h[t]` and `stopgrad(embed(tgt[t]))`.
        # `valid[t] & valid[t+1]` guarantees `t, t+1, t+2` are strictly within the same document segment.
        ok = valid[:-1] & valid[1:] & (cat[1:] >= 4) & (cat[1:] <= 7)
        idx = torch.nonzero(ok, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            ok2 = valid[:-1] & valid[1:]
            idx = torch.nonzero(ok2, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            return h.new_zeros((), dtype=torch.float32)
        if idx.numel() > cap:
            step = max(1, idx.numel() // cap)
            idx = idx[::step][:cap]
        h_sel = M.rms_norm_f32(h[idx], self.norm_h, self.eps).to(torch.bfloat16)
        with torch.no_grad():
            e_next = embed_fn(tgt[idx])
        e_sel = M.rms_norm_f32(e_next.detach(), self.norm_e, self.eps).to(torch.bfloat16)
        x = torch.cat([h_sel, e_sel], dim=-1)
        z = F.linear(x, self.proj.weight.to(torch.bfloat16))
        z = M.rms_norm_f32(z, self.out_norm, self.eps).to(torch.bfloat16)
        logits = (z @ lm_head_w.detach().to(torch.bfloat16).t()).float()
        return F.cross_entropy(logits, tgt[idx + 1])


# --------------------------------------------------------------- EngramMuonH Optimizer
NS_COEFFS = (3.4445, -4.7750, 2.0315)


@torch.no_grad()
def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-5) -> torch.Tensor:
    """Bit-exact scratch-reuse Newton-Schulz (`sr-53/inkling-adamh-buffer@cfbbd83b`)."""
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        C = A @ A
        A.mul_(b).add_(C.mul_(c))
        del C
        Y = A @ X
        X.mul_(a).add_(Y)
        del A, Y
    return X


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: float) -> torch.Tensor:
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def clip_grads_(grads, max_norm: float) -> torch.Tensor:
    if not grads:
        return torch.zeros(())
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm.clamp(min=1e-12), max=1.0))
    return norm


class EngramMuonH:
    """MuonH (2D block matrices + Engram kv_proj) + AdamH (lm_head with annealed beta2) + Fused AdamW
    (decoupled WD on embed & Engram tables, 0 WD on 1D/3D norms/scales/queries/sconvs + optional TF-MTP-2).
    """

    def __init__(
        self,
        model: M.EngramInkling2,
        mtp_head: TFMTP2Head = None,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.95,
        eps: float = 1e-12,
        max_grad_norm: float = 1.0,
        wd_emb: float = 0.0,
        wd_engram: float = 0.16,
        engram_lr_mult: float = 1.5,
    ):
        self.m = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.engram_lr_mult = float(engram_lr_mult)

        # 1. Separate Engram hash tables FIRST (2D `[K*M, d_h]` -> decoupled AdamW, NEVER MuonH!)
        engram_tables = [blk.engram.table for blk in model.layers if blk.engram is not None]
        engram_ids = {id(p) for p in engram_tables}

        # 2. MuonH matrices: all dense 2D params in `model.layers` (includes `engram.kv_proj.weight`, excludes `engram.table`)
        self.muon = [p for blk in model.layers for p in blk.parameters() if p.ndim == 2 and id(p) not in engram_ids]
        self.muon_init_norm = [float(torch.linalg.matrix_norm(p.detach().float()).item()) for p in self.muon]
        self.fball_min_scale = 0.25
        self.buf = [torch.zeros_like(p) for p in self.muon]
        self.groups = {}
        for i, p in enumerate(self.muon):
            self.groups.setdefault(tuple(sorted(p.shape)), []).append(i)

        # 3. AdamH on `lm_head.weight` (Frobenius sphere, exact dynamic-beta2 bias correction)
        self.head = model.lm_head.weight
        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        self.h_bc1_w = 0.0
        self.h_bc2_w = 0.0

        # 4. Fused AdamW: embed (wd_emb), engram tables (wd_engram, lr * engram_lr_mult), scalar/1D/3D (wd=0)
        muon_ids = {id(p) for p in self.muon}
        special_ids = muon_ids | engram_ids | {id(model.embed.weight), id(model.lm_head.weight)}
        scalar_params = [p for p in model.parameters() if id(p) not in special_ids]
        if mtp_head is not None:
            scalar_params.extend(list(mtp_head.parameters()))

        self.adam_params = [model.embed.weight] + engram_tables + scalar_params
        expected_n = sum(p.numel() for p in model.parameters()) + (
            sum(p.numel() for p in mtp_head.parameters()) if mtp_head is not None else 0
        )
        got_n = sum(p.numel() for p in self.muon + [self.head] + self.adam_params)
        assert got_n == expected_n, f"Optimizer parameter routing mismatch: {got_n} != {expected_n}"

        pgs = [{"params": [model.embed.weight], "lr": 0.0, "weight_decay": float(wd_emb), "base_wd": float(wd_emb), "lr_scale": 1.0}]
        if engram_tables:
            pgs.append({
                "params": engram_tables,
                "lr": 0.0,
                "weight_decay": float(wd_engram),
                "base_wd": float(wd_engram),
                "lr_scale": float(engram_lr_mult),
            })
        if scalar_params:
            pgs.append({"params": scalar_params, "lr": 0.0, "weight_decay": 0.0, "base_wd": 0.0, "lr_scale": 1.0})

        self.adam = torch.optim.AdamW(
            pgs, lr=0.0, betas=(self.b1, self.b2), eps=self.eps,
            fused=model.embed.weight.is_cuda,
        )

    @torch.no_grad()
    def step(
        self,
        lr: float,
        adam_lr: float,
        momentum: float,
        beta2: float,
        wait=lambda g: None,
        fball_scale: float | None = None,
        wd_scale: float = 1.0,
    ):
        stats = {}
        # 1. MuonH (zero-alloc in-place Nesterov + LR-integral contracting Frobenius-Ball retraction)
        wait("muon")
        g_muon = [p.grad if p.grad is not None else torch.zeros_like(p) for p in self.muon]
        stats["gnorm_muon"] = clip_grads_(g_muon, self.mgn)
        torch._foreach_mul_(self.buf, momentum)
        torch._foreach_add_(self.buf, g_muon)
        torch._foreach_add_(g_muon, self.buf, alpha=momentum)
        upd = g_muon
        use_fb = fball_scale is not None and float(fball_scale) < 0.999999
        fb_sc = max(self.fball_min_scale, min(1.0, float(fball_scale))) if use_fb else 1.0
        for idx in self.groups.values():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            newP = norm_preserving(P, newton_schulz(U), lr)
            if use_fb:
                for i_p, p, t, q in zip(idx, ps, tr, newP.unbind(0)):
                    q_out = q.mT if t else q
                    cur_n = torch.linalg.matrix_norm(q_out).clamp(min=1e-10)
                    p.copy_(q_out * ((self.muon_init_norm[i_p] * fb_sc) / cur_n))
            else:
                for p, t, q in zip(ps, tr, newP.unbind(0)):
                    p.copy_(q.mT if t else q)

        # 2. AdamH on lm_head (in-place buffer reuse: `sr-53/inkling-adamh-buffer@cfbbd83b`)
        wait("head")
        gh = self.head.grad if self.head.grad is not None else torch.zeros_like(self.head)
        stats["gnorm_head"] = clip_grads_([gh], self.mgn)
        self.h_mu.lerp_(gh, 1.0 - self.b1)
        self.h_nu.mul_(beta2).addcmul_(gh, gh, value=1.0 - beta2)
        self.h_bc1_w = self.h_bc1_w * self.b1 + (1.0 - self.b1)
        self.h_bc2_w = self.h_bc2_w * beta2 + (1.0 - beta2)
        den = (self.h_nu / self.h_bc2_w).sqrt_().add_(self.eps)
        u_h = (self.h_mu / self.h_bc1_w).div_(den)
        del den
        P_h = self.head[None]
        U_h = u_h[None]
        pn = torch.linalg.matrix_norm(P_h, keepdim=True)
        un = torch.linalg.matrix_norm(U_h, keepdim=True).clamp_(min=1e-10)
        U_h.mul_(lr).mul_(pn).div_(un)
        P_h.sub_(U_h)
        P_h.div_(torch.linalg.matrix_norm(P_h, keepdim=True).clamp_(min=1e-10)).mul_(pn)
        del u_h, U_h

        # 3. Fused AdamW on embed, engram tables, scalar/1D/3D + MTP
        wait("adam")
        for p in self.adam_params:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
        g_adam = [p.grad for p in self.adam_params]
        stats["gnorm_adam"] = clip_grads_(g_adam, self.mgn)
        wd_sc = max(0.0, float(wd_scale))
        for pg in self.adam.param_groups:
            pg["lr"] = adam_lr * pg["lr_scale"]
            pg["betas"] = (self.b1, beta2)
            pg["weight_decay"] = pg["base_wd"] * wd_sc
        self.adam.step()
        return stats


# --------------------------------------------------------------- Multi-Horizon Frobenius-Spherical SWA + BEMA
class FrobeniusBEMA:
    """Rank-0 CPU Multi-Horizon Frobenius-Spherical SWA + BEMA + EDM2 Power-EMA tracker."""

    def __init__(self, model: M.EngramInkling2, pema_gamma: float = 5.0):
        # Record exact Frobenius sphere norms of 2D MuonH/AdamH matrices at init (excluding Engram tables!)
        self.sphere_norms = {}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if (name == "lm_head.weight") or (
                    name.startswith("layers.") and p.ndim == 2 and not name.endswith(".engram.table")
                ):
                    self.sphere_norms[name] = float(torch.linalg.matrix_norm(p.detach().float()).item())
        self.anchor = None
        self.wide_sum = None
        self.wide_n = 0
        self.tight_sum = None
        self.tight_n = 0
        self.ema = None
        self.ema_w = 0.0
        self.pema_gamma = float(pema_gamma)
        self.pema = None
        self.pema_prev_step = 0

    @staticmethod
    def _extract_cpu_sd(model: M.EngramInkling2) -> dict:
        out = {}
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if k == "embed.weight":
                    out[k] = model.folded_embed_weight().float().cpu()
                else:
                    out[k] = v.detach().float().cpu().clone()
        return out

    def _project_sphere(self, sd: dict, target_norms: dict = None) -> dict:
        norms = target_norms if target_norms is not None else self.sphere_norms
        out = {}
        for k, v in sd.items():
            rn = norms.get(k)
            if rn is not None and v.ndim == 2:
                vn = float(torch.linalg.matrix_norm(v).item())
                out[k] = v * (rn / max(vn, 1e-10))
            else:
                out[k] = v
        return out

    def update(self, model: M.EngramInkling2, frac: float, decay_start: float, step: int = 0):
        cur = self._extract_cpu_sd(model)
        # Cadence-invariant continuous-time EDM2 Power-EMA: beta = (t_prev / t)^(gamma + 1)
        t = max(1, int(step)) if int(step) > 0 else (self.pema_prev_step + 1)
        if self.pema is None or self.pema_prev_step <= 0:
            self.pema = {k: v.clone() for k, v in cur.items()}
        elif t > self.pema_prev_step:
            beta = (float(self.pema_prev_step) / float(t)) ** (self.pema_gamma + 1.0)
            alpha = 1.0 - beta
            for k, v in cur.items():
                self.pema[k].mul_(beta).add_(v, alpha=alpha)
        self.pema_prev_step = max(self.pema_prev_step, t)

        if frac < decay_start:
            return
        if self.anchor is None:
            self.anchor = {k: v.clone() for k, v in cur.items()}
            self.wide_sum = {k: v.clone() for k, v in cur.items()}
            self.wide_n = 1
            self.ema = {k: v.clone() for k, v in cur.items()}
            self.ema_w = 1.0
        else:
            for k, v in cur.items():
                self.wide_sum[k].add_(v)
                self.ema[k].mul_(0.88).add_(v, alpha=0.12)
            self.wide_n += 1
            self.ema_w = self.ema_w * 0.88 + 0.12

        if frac >= 0.88:
            if self.tight_sum is None:
                self.tight_sum = {k: v.clone() for k, v in cur.items()}
                self.tight_n = 1
            else:
                for k, v in cur.items():
                    self.tight_sum[k].add_(v)
                self.tight_n += 1

    def build_candidates(self, model: M.EngramInkling2) -> dict:
        final_sd = self._extract_cpu_sd(model)
        target_norms = {
            k: float(torch.linalg.matrix_norm(final_sd[k]).item())
            for k in self.sphere_norms
            if k in final_sd and final_sd[k].ndim == 2
        }
        cands = {"final": final_sd}
        # Priority order (strongest OOS candidates first in case eval_deadline_s triggers)
        if self.ema is not None and self.anchor is not None and self.wide_n >= 3:
            for alpha in (0.40, 0.55, 0.25):
                bema = {k: (1.0 - alpha) * self.ema[k] + alpha * self.anchor[k] for k in self.ema}
                cands[f"bema_{alpha:.2f}"] = self._project_sphere(bema, target_norms)
        if self.pema is not None and self.pema_prev_step > 0:
            cands["sph_pema5"] = self._project_sphere(self.pema, target_norms)
        if self.wide_n >= 2:
            cands["wide"] = self._project_sphere({k: v / float(self.wide_n) for k, v in self.wide_sum.items()}, target_norms)
        if self.ema is not None and self.anchor is not None and self.wide_n >= 3:
            alpha = 0.15
            bema = {k: (1.0 - alpha) * self.ema[k] + alpha * self.anchor[k] for k in self.ema}
            cands["bema_0.15"] = self._project_sphere(bema, target_norms)
        if self.tight_n >= 2:
            cands["tight"] = self._project_sphere({k: v / float(self.tight_n) for k, v in self.tight_sum.items()}, target_norms)
        return cands


# --------------------------------------------------------------- Exact Val / Mem-Gap BPB Evaluator
@torch.no_grad()
def eval_docs_bpb(
    model: M.EngramInkling2,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    doc_indices: list[int],
    pb_lens: np.ndarray,
    eos_id: int,
    seq_len: int,
    device,
) -> dict:
    """Computes exact strided-window (`L=seq_len, S=seq_len//2`) `bpb_tool_args` & `bpb_all` on `doc_indices`."""
    if not doc_indices:
        return {"bpb_args": float("nan"), "bpb_all": float("nan"), "args_bytes": 0, "all_bytes": 0}
    was_train = model.training
    model.eval()
    W_bf16 = model.lm_head.weight.detach().to(torch.bfloat16)
    T = int(seq_len)
    S = max(1, T // 2)
    args_nats, args_bytes = 0.0, 0
    all_nats, all_bytes = 0.0, 0
    ln2 = math.log(2.0)

    for d_idx in doc_indices:
        slo, shi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
        ids_full = np.asarray(toks[slo:shi], dtype=np.int64)
        cat_full = np.asarray(cats[slo:shi], dtype=np.uint8)
        L = len(ids_full)
        if L < 2:
            continue
        prev = 0
        lo = 0
        while True:
            hi = min(L, lo + T)
            seg_ids = ids_full[lo:hi]
            seg_cat = cat_full[lo:hi]
            t_in = torch.from_numpy(seg_ids).to(device)
            cu, mx = M.doc_boundaries(t_in.unsqueeze(0), eos_id)
            h = model.hidden(t_in, cu, mx)
            # Score next-token predictions strictly for `pos >= max(0, prev - lo - 1)` up to `len - 2`
            s_lo = max(0, prev - lo - 1) if prev > lo else 0
            s_hi = len(seg_ids) - 1
            if s_hi > s_lo:
                h_s = h[s_lo:s_hi]
                tgt_np = seg_ids[s_lo + 1:s_hi + 1]
                cat_np = seg_cat[s_lo + 1:s_hi + 1]
                tgt_t = torch.from_numpy(tgt_np).to(device)
                # Chunked NLL in FP32 without materializing full N x V
                nll_chunks = []
                for c0 in range(0, h_s.shape[0], 4096):
                    c1 = min(h_s.shape[0], c0 + 4096)
                    lg = (h_s[c0:c1] @ W_bf16.t()).float()
                    lse = torch.logsumexp(lg, dim=-1)
                    tl = lg.gather(1, tgt_t[c0:c1, None]).squeeze(1)
                    nll_chunks.append((lse - tl).cpu().numpy())
                nll = np.concatenate(nll_chunks)
                blens = pb_lens[tgt_np]
                valid_b = blens > 0
                all_nats += float(nll[valid_b].sum())
                all_bytes += int(blens[valid_b].sum())
                m_args = valid_b & ((cat_np == 6) | (cat_np == 7))
                if np.any(m_args):
                    args_nats += float(nll[m_args].sum())
                    args_bytes += int(blens[m_args].sum())
            if hi >= L:
                break
            prev = hi
            lo += S

    if was_train:
        model.train()
    return {
        "bpb_args": round((args_nats / ln2) / max(1, args_bytes), 5) if args_bytes > 0 else float("nan"),
        "bpb_all": round((all_nats / ln2) / max(1, all_bytes), 5) if all_bytes > 0 else float("nan"),
        "args_bytes": int(args_bytes),
        "all_bytes": int(all_bytes),
    }


@torch.no_grad()
def calibrate_static_temp(
    model: M.EngramInkling2,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    doc_indices: list[int],
    pb_lens: np.ndarray,
    eos_id: int,
    seq_len: int,
    device,
    taus: tuple[float, ...] = (0.94, 0.96, 0.98, 1.00, 1.015, 1.03, 1.045, 1.06, 1.08, 1.10, 1.13, 1.16, 1.20),
    min_gain_bpb: float = 5e-5,
    min_bytes: int = 5000,
) -> dict:
    """Single-pass unseen-repo static temperature calibration on `<tool_args>` (folded into `lm_head.weight`, 0 scoring overhead)."""
    if not doc_indices:
        return {"tau": 1.0, "bpb_1": float("nan"), "bpb_best": float("nan"), "applied": False}
    was_train = model.training
    model.eval()
    W_bf16 = model.lm_head.weight.detach().to(torch.bfloat16)
    T, S = int(seq_len), max(1, int(seq_len) // 2)
    nll_sums = np.zeros(len(taus), dtype=np.float64)
    args_bytes = 0
    for d_idx in doc_indices:
        slo, shi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
        ids_full = np.asarray(toks[slo:shi], dtype=np.int64)
        cat_full = np.asarray(cats[slo:shi], dtype=np.uint8)
        L = len(ids_full)
        if L < 2:
            continue
        prev, lo = 0, 0
        while True:
            hi = min(L, lo + T)
            seg_ids = ids_full[lo:hi]
            seg_cat = cat_full[lo:hi]
            t_in = torch.from_numpy(seg_ids).to(device)
            cu, mx = M.doc_boundaries(t_in.unsqueeze(0), eos_id)
            h = model.hidden(t_in, cu, mx)
            s_lo = max(0, prev - lo - 1) if prev > lo else 0
            s_hi = len(seg_ids) - 1
            if s_hi > s_lo:
                tgt_np = seg_ids[s_lo + 1:s_hi + 1]
                cat_np = seg_cat[s_lo + 1:s_hi + 1]
                m_args = (pb_lens[tgt_np] > 0) & ((cat_np == 6) | (cat_np == 7))
                if np.any(m_args):
                    sel = np.flatnonzero(m_args)
                    args_bytes += int(pb_lens[tgt_np[sel]].sum())
                    h_a = h[torch.from_numpy(sel + s_lo).to(device)]
                    tgt_a = torch.from_numpy(tgt_np[sel]).to(device)
                    for c0 in range(0, h_a.shape[0], 2048):
                        c1 = min(h_a.shape[0], c0 + 2048)
                        lg = (h_a[c0:c1] @ W_bf16.t()).float()
                        tb = tgt_a[c0:c1]
                        for ti, tau in enumerate(taus):
                            nll_sums[ti] += float(F.cross_entropy(lg * (1.0 / tau), tb, reduction="sum").item())
            if hi >= L:
                break
            prev = hi
            lo += S
    if was_train:
        model.train()
    if args_bytes < min_bytes:
        return {"tau": 1.0, "bpb_1": float("nan"), "bpb_best": float("nan"), "applied": False, "args_bytes": int(args_bytes)}
    ln2_b = math.log(2.0) * float(args_bytes)
    bpbs = [float(x) / ln2_b for x in nll_sums]
    i1 = taus.index(1.00)
    ib = int(np.argmin(bpbs))
    bpb_1, bpb_b = bpbs[i1], bpbs[ib]
    applied = (ib != i1) and (bpb_b <= bpb_1 - min_gain_bpb)
    tau_sel = float(taus[ib]) if applied else 1.0
    return {
        "tau": tau_sel,
        "bpb_1": round(bpb_1, 5),
        "bpb_best": round(bpb_b if applied else bpb_1, 5),
        "applied": bool(applied),
        "args_bytes": int(args_bytes),
    }


@torch.no_grad()
def calibrate_ensemble_blend(
    models: list[M.EngramInkling2],
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    doc_indices: list[int],
    pb_lens: np.ndarray,
    eos_id: int,
    seq_len: int,
    device,
    was: tuple[float, ...] = (0.35, 0.45, 0.50, 0.55, 0.65),
    betas: tuple[float, ...] = (0.0, 0.25, 0.50, 0.65, 0.80, 1.0),
    temps: tuple[float, ...] = (0.95, 0.975, 1.00, 1.025, 1.05, 1.08),
    min_temp_gain_bpb: float = 5e-5,
) -> dict:
    """Single-pass unseen-repo static `(w_a, beta_geo)` + optional post-blend `temp` calibration (strictly causal, 0 TTA)."""
    if not doc_indices or len(models) != 2:
        return {"weights": [0.5, 0.5], "beta_geo": 0.0, "temp": 1.0, "bpb": float("nan"), "grid": {}}
    Ws = [m.lm_head.weight.detach().to(torch.bfloat16) for m in models]
    for m in models:
        m.eval()
    T, S = int(seq_len), max(1, int(seq_len) // 2)
    n_w, n_b = len(was), len(betas)
    nll_wb = np.zeros((n_w, n_b), dtype=np.float64)
    args_bytes = 0
    log_was = [(math.log(w), math.log(1.0 - w)) for w in was]
    log_betas = [(math.log(max(1.0 - b, 1e-12)), math.log(max(b, 1e-12))) for b in betas]

    for d_idx in doc_indices:
        slo, shi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
        ids_full = np.asarray(toks[slo:shi], dtype=np.int64)
        cat_full = np.asarray(cats[slo:shi], dtype=np.uint8)
        L = len(ids_full)
        if L < 2:
            continue
        prev, lo = 0, 0
        while True:
            hi = min(L, lo + T)
            seg_ids = ids_full[lo:hi]
            seg_cat = cat_full[lo:hi]
            t_in = torch.from_numpy(seg_ids).to(device)
            cu, mx = M.doc_boundaries(t_in.unsqueeze(0), eos_id)
            h0 = models[0].hidden(t_in, cu, mx)
            h1 = models[1].hidden(t_in, cu, mx)
            s_lo = max(0, prev - lo - 1) if prev > lo else 0
            s_hi = len(seg_ids) - 1
            if s_hi > s_lo:
                tgt_np = seg_ids[s_lo + 1:s_hi + 1]
                cat_np = seg_cat[s_lo + 1:s_hi + 1]
                m_args = (pb_lens[tgt_np] > 0) & ((cat_np == 6) | (cat_np == 7))
                if np.any(m_args):
                    sel = np.flatnonzero(m_args)
                    args_bytes += int(pb_lens[tgt_np[sel]].sum())
                    sel_t = torch.from_numpy(sel + s_lo).to(device)
                    tgt_t = torch.from_numpy(tgt_np[sel]).to(device)
                    h0_a = h0[sel_t]
                    h1_a = h1[sel_t]
                    for c0 in range(0, h0_a.shape[0], 2048):
                        c1 = min(h0_a.shape[0], c0 + 2048)
                        tb = tgt_t[c0:c1, None]
                        lg0 = (h0_a[c0:c1] @ Ws[0].t()).float()
                        lp0 = lg0 - torch.logsumexp(lg0, dim=-1, keepdim=True)
                        lg1 = (h1_a[c0:c1] @ Ws[1].t()).float()
                        lp1 = lg1 - torch.logsumexp(lg1, dim=-1, keepdim=True)
                        for wi, (wa, (lwa, lwb)) in enumerate(zip(was, log_was)):
                            wb = 1.0 - wa
                            lp_lin = torch.logaddexp(lp0 + lwa, lp1 + lwb)
                            lp_geo = wa * lp0 + wb * lp1
                            lp_geo = lp_geo - torch.logsumexp(lp_geo, dim=-1, keepdim=True)
                            t_lin = lp_lin.gather(1, tb).squeeze(1)
                            t_geo = lp_geo.gather(1, tb).squeeze(1)
                            for bi, (bg, (l1mb, lb)) in enumerate(zip(betas, log_betas)):
                                if bg <= 1e-7:
                                    nll_wb[wi, bi] += float((-t_lin).sum().item())
                                elif bg >= 1.0 - 1e-7:
                                    nll_wb[wi, bi] += float((-t_geo).sum().item())
                                else:
                                    nll_wb[wi, bi] += float((-torch.logaddexp(t_lin + l1mb, t_geo + lb)).sum().item())
            if hi >= L:
                break
            prev = hi
            lo += S

    if args_bytes <= 0:
        return {"weights": [0.5, 0.5], "beta_geo": 0.0, "temp": 1.0, "bpb": float("nan"), "grid": {}}
    ln2_b = math.log(2.0) * float(args_bytes)
    grid = {}
    best_wi, best_bi = 2, 0
    best_bpb = float("inf")
    for wi, wa in enumerate(was):
        for bi, bg in enumerate(betas):
            b = float(nll_wb[wi, bi]) / ln2_b
            grid[f"w{wa:.2f}_bg{bg:.2f}"] = round(b, 5)
            if b < best_bpb:
                best_bpb = b
                best_wi, best_bi = wi, bi
    wa_sel = float(was[best_wi])
    bg_sel = float(betas[best_bi])
    wb_sel = 1.0 - wa_sel

    # Optional single-pass post-blend temperature refinement when args_bytes >= 5000
    temp_sel = 1.0
    temp_bpb = best_bpb
    if args_bytes >= 5000 and len(temps) > 1:
        nll_t = np.zeros(len(temps), dtype=np.float64)
        lwa, lwb = math.log(wa_sel), math.log(wb_sel)
        l1mb, lb = math.log(max(1.0 - bg_sel, 1e-12)), math.log(max(bg_sel, 1e-12))
        for d_idx in doc_indices:
            slo, shi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
            ids_full = np.asarray(toks[slo:shi], dtype=np.int64)
            cat_full = np.asarray(cats[slo:shi], dtype=np.uint8)
            L = len(ids_full)
            if L < 2:
                continue
            prev, lo = 0, 0
            while True:
                hi = min(L, lo + T)
                seg_ids = ids_full[lo:hi]
                seg_cat = cat_full[lo:hi]
                t_in = torch.from_numpy(seg_ids).to(device)
                cu, mx = M.doc_boundaries(t_in.unsqueeze(0), eos_id)
                h0 = models[0].hidden(t_in, cu, mx)
                h1 = models[1].hidden(t_in, cu, mx)
                s_lo = max(0, prev - lo - 1) if prev > lo else 0
                s_hi = len(seg_ids) - 1
                if s_hi > s_lo:
                    tgt_np = seg_ids[s_lo + 1:s_hi + 1]
                    cat_np = seg_cat[s_lo + 1:s_hi + 1]
                    m_args = (pb_lens[tgt_np] > 0) & ((cat_np == 6) | (cat_np == 7))
                    if np.any(m_args):
                        sel = np.flatnonzero(m_args)
                        sel_t = torch.from_numpy(sel + s_lo).to(device)
                        tgt_t = torch.from_numpy(tgt_np[sel]).to(device)
                        h0_a = h0[sel_t]
                        h1_a = h1[sel_t]
                        for c0 in range(0, h0_a.shape[0], 2048):
                            c1 = min(h0_a.shape[0], c0 + 2048)
                            tb = tgt_t[c0:c1]
                            lg0 = (h0_a[c0:c1] @ Ws[0].t()).float()
                            lp0 = lg0 - torch.logsumexp(lg0, dim=-1, keepdim=True)
                            lg1 = (h1_a[c0:c1] @ Ws[1].t()).float()
                            lp1 = lg1 - torch.logsumexp(lg1, dim=-1, keepdim=True)
                            if bg_sel <= 1e-7:
                                comb = torch.logaddexp(lp0 + lwa, lp1 + lwb)
                            elif bg_sel >= 1.0 - 1e-7:
                                comb = wa_sel * lp0 + wb_sel * lp1
                                comb = comb - torch.logsumexp(comb, dim=-1, keepdim=True)
                            else:
                                lp_lin = torch.logaddexp(lp0 + lwa, lp1 + lwb)
                                lp_geo = wa_sel * lp0 + wb_sel * lp1
                                lp_geo = lp_geo - torch.logsumexp(lp_geo, dim=-1, keepdim=True)
                                comb = torch.logaddexp(lp_lin + l1mb, lp_geo + lb)
                            for ti, tau in enumerate(temps):
                                nll_t[ti] += float(F.cross_entropy(comb * (1.0 / tau), tb, reduction="sum").item())
                if hi >= L:
                    break
                prev = hi
                lo += S
        t_bpbs = [float(x) / ln2_b for x in nll_t]
        i1 = temps.index(1.00)
        ib = int(np.argmin(t_bpbs))
        if ib != i1 and t_bpbs[ib] <= t_bpbs[i1] - min_temp_gain_bpb:
            temp_sel = float(temps[ib])
            temp_bpb = t_bpbs[ib]

    return {
        "weights": [wa_sel, wb_sel],
        "beta_geo": bg_sel,
        "temp": temp_sel,
        "bpb": round(temp_bpb, 5),
        "bpb_uncal": round(best_bpb, 5),
        "args_bytes": int(args_bytes),
        "grid": grid,
    }


# --------------------------------------------------------------- Schedule + Export Helpers
def lr_and_drop_schedule(
    frac: float,
    step: int,
    warmup_steps: int,
    wsd_decay: float,
    min_lr_frac: float,
    beta2_start: float,
    beta2_end: float,
    mom_start: float,
    mom_end: float,
    emb_drop: float,
    mlp_drop: float,
    engram_drop: float,
):
    """Warmup -> Stable -> `1 - sqrt` Straight-to-Zero WSD Cooldown + Beta2/Mom/Dropout Annealing."""
    decay_start = max(0.05, 1.0 - float(wsd_decay))
    if step < warmup_steps:
        lr_scale = float(step + 1) / float(max(1, warmup_steps))
        cool_p = 0.0
    elif frac < decay_start:
        lr_scale = 1.0
        cool_p = 0.0
    else:
        cool_p = min(1.0, max(0.0, (frac - decay_start) / max(1e-6, 1.0 - decay_start)))
        # `1 - sqrt(p)` cooldown (smooth fast early drop + long fine convergence tail)
        lr_scale = min_lr_frac + (1.0 - min_lr_frac) * (1.0 - math.sqrt(cool_p))

    beta2 = beta2_start + (beta2_end - beta2_start) * cool_p
    mom = mom_start + (mom_end - mom_start) * cool_p
    drop_mult = 1.0 - cool_p
    return (
        lr_scale,
        beta2,
        mom,
        emb_drop * drop_mult,
        mlp_drop * drop_mult,
        engram_drop * drop_mult,
    )


def _fball_scale_schedule(
    frac: float,
    final_scale: float,
    wsd_decay: float,
    min_lr_frac: float,
) -> float | None:
    """Budget-invariant WSD LR-integral Frobenius-Ball radius schedule (`sr-57 #1ef4f49`)."""
    fs = float(final_scale)
    if fs >= 0.999999:
        return None
    fs = max(0.25, fs)
    cd = max(0.05, 1.0 - float(wsd_decay))
    m = max(0.0, float(min_lr_frac))

    def _F(x: float) -> float:
        x = max(0.0, min(1.0, x))
        if x <= cd or cd >= 0.999999:
            return x
        t = min(1.0, (x - cd) / max(1e-6, 1.0 - cd))
        return cd + (1.0 - cd) * (t - (2.0 / 3.0) * (1.0 - m) * (t ** 1.5))

    return fs ** (_F(float(frac)) / max(1e-6, _F(1.0)))


def category_weights_for_frac(args, frac: float, device) -> torch.Tensor:
    base = [
        args.w_tool, args.w_sys, args.w_user, args.w_think,
        args.w_reply, args.w_tc_shell, args.w_args_synth, args.w_args_copy, args.w_copy_src,
    ]
    if frac > args.anneal_start:
        p = min(1.0, (frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start))
        # Healthy context floor (`w_ctx_min = 0.40`): mildly focus on tool_args without starving context
        ctx_mult = 1.0 - p * (1.0 - args.w_ctx_min)
        for ci in (0, 2, 3):
            base[ci] = base[ci] * ctx_mult
    return torch.tensor(base, dtype=torch.float32, device=device)


def export_compact_state_dict(sd: dict) -> dict:
    """Packs BF16-consumed 2D weights & Engram tables as BF16 while keeping 1D/3D norms/scales/queries & embed FP32."""
    out = {}
    for k, v in sd.items():
        t = v.detach().cpu()
        if (k.endswith(".weight") and t.ndim == 2 and k != "embed.weight") or k.endswith(".engram.table"):
            out[k] = t.to(torch.bfloat16).contiguous()
        else:
            out[k] = t.to(torch.float32).contiguous()
    return out


def _parse_int_tuple(s: str) -> tuple[int, ...]:
    s = (s or "").strip()
    if not s:
        return ()
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def _resolve_total_budget_s(args) -> float:
    if args.target_total_wall > 0:
        return float(args.target_total_wall)
    env_b = os.environ.get("NANOTB_BUDGET_S") or os.environ.get("BUDGET_SECONDS")
    if env_b:
        try:
            return float(env_b)
        except ValueError:
            pass
    bj = os.path.join(HERE, "budget.json")
    if os.path.isfile(bj):
        try:
            with open(bj, "r", encoding="utf-8") as f:
                return float(json.load(f).get("seconds", 21600.0))
        except Exception:
            pass
    return 21600.0


# --------------------------------------------------------------- Single-Model Training Routine
def train_single_model(
    cfg: dict,
    seed: int,
    train_budget_s: float,
    eval_deadline_s: float,
    toks: np.ndarray,
    cats: np.ndarray,
    offs: np.ndarray,
    plan: DP.TMSARSTwinPlan,
    sess_hashes: np.ndarray,
    ctok: M.CopyTikTok,
    val_docs: list[int],
    train_probe: list[int],
    args,
    rank: int,
    world: int,
    use_ddp: bool,
    device,
    tag: str = "M0",
):
    global _CE_CHUNK_FN
    t_start = time.perf_counter()

    model = M.EngramInkling2(cfg).to(device)
    model.init_weights(seed=seed)
    all_specials = set(ctok.special_tokens.values()) | set(getattr(ctok, "system_bodies", {}).values())
    if args.use_surface_emb:
        _, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
        model.surface_rows = lexical.surface_rows(
            ctok.pb, canon_lut, specials=all_specials
        ).to(device)

    # Directed +1 Positive-PMI SVD init on private slice 0..r (<= D//4 <= D//2), strictly on non-holdout train docs
    if rank == 0 and int(args.pmi_rank) > 0:
        pmi_r_eff = min(int(args.pmi_rank), cfg["hidden"] // 4)
        if pmi_r_eff > 0:
            holdout_set = set(np.flatnonzero(plan.is_excl).tolist())
            pairs = lexical.sample_directed_pairs_from_corpus(
                toks, offs, holdout_set, ctok.vocab_size, ctok.eos_id, seed=seed + 8301
            )
            pmi_fitted, pmi_stats = lexical.compute_pmi_svd_factors(
                pairs, ctok.vocab_size, pmi_r_eff, seed=seed + 8301, device=device
            )
            n_in, n_out = lexical.install_pmi_init(
                model.embed.weight, model.lm_head.weight, pmi_fitted, special_ids=all_specials
            )
            print(
                f"[{tag}] PMI-SVD rank={pmi_stats['rank']} nnz={pmi_stats['nnz']} "
                f"active={n_in}/{n_out} elapsed={pmi_stats['elapsed_s']}s",
                flush=True,
            )

    mtp_head = TFMTP2Head(cfg["hidden"], eps=cfg["eps"]).to(device) if args.mtp2_weight > 0.0 else None

    if rank == 0:
        pc = model.param_counts()
        print(
            f"[{tag}] Pure-Trunk EngramInkling2 | L={cfg['layers']} [{cfg['loop_start']}+"
            f"{cfg['loop_num_passes']}x{cfg['loop_end']-cfg['loop_start']}+{cfg['layers']-cfg['loop_end']}] "
            f"D={cfg['hidden']} I={cfg['inter']} engram={cfg['engram_layers']} | "
            f"params: dense={pc['dense_non_embed']/1e6:.1f}M (logical={pc['logical_dense']/1e6:.1f}M) "
            f"engram={pc['engram']/1e6:.1f}M emb+head={pc['embed_plus_head']/1e6:.1f}M "
            f"total={pc['total']/1e6:.1f}M | budget={train_budget_s:.1f}s",
            flush=True,
        )

    if use_ddp:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)
        if mtp_head is not None:
            for p in mtp_head.parameters():
                dist.broadcast(p.data, src=0)

    if args.compile and device.type == "cuda":
        try:
            torch._dynamo.config.recompile_limit = 64
            torch._dynamo.config.cache_size_limit = 64
        except Exception:
            pass
        M.compile_blocks()
        _CE_CHUNK_FN = torch.compile(_ce_chunk_grad)
    else:
        M.uncompile_blocks()
        _CE_CHUNK_FN = _ce_chunk_grad

    opt = EngramMuonH(
        model,
        mtp_head=mtp_head,
        momentum=args.muon_mom_start,
        beta1=args.beta1,
        beta2=args.beta2_start,
        max_grad_norm=args.max_grad_norm,
        wd_emb=args.wd_emb,
        wd_engram=args.wd_engram,
        engram_lr_mult=args.engram_lr_mult,
    )
    bema = FrobeniusBEMA(model) if rank == 0 else None

    gW_head = torch.empty_like(model.lm_head.weight)

    # Pre-loop worst-case peak-VRAM probe (`off` -> `loop` -> `all`) with zero NCCL inside try/except (KNOWN_FAILURES #7)
    if args.grad_ckpt:
        model.grad_ckpt_mode = "all"
        model.use_grad_ckpt = True
    elif args.grad_ckpt_mode != "auto":
        model.grad_ckpt_mode = args.grad_ckpt_mode
        model.use_grad_ckpt = (args.grad_ckpt_mode == "all")
    elif device.type == "cuda":
        bl_probe = max(1, int(args.batch) // max(1, world))
        T_probe = int(cfg["seq_len"])
        N_probe = bl_probe * T_probe
        chosen_mode = "all"
        for cand_mode in ("off", "loop"):
            model.grad_ckpt_mode = cand_mode
            model.use_grad_ckpt = False
            model.set_dropout(args.emb_drop, args.mlp_drop, args.engram_drop)
            oom_flag = 0.0
            peak_gb = 0.0
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                model.zero_grad(set_to_none=True)
                if mtp_head is not None:
                    mtp_head.zero_grad(set_to_none=True)
                ids_p = torch.arange(N_probe, device=device, dtype=torch.long) % max(16, int(cfg["vocab"]) - 16)
                cu_p = torch.arange(0, bl_probe + 1, device=device, dtype=torch.int32) * T_probe
                tgt_p = (ids_p + 1) % max(16, int(cfg["vocab"]) - 16)
                cat_p = torch.full((N_probe,), 6, device=device, dtype=torch.uint8)
                val_p = torch.ones((N_probe,), device=device, dtype=torch.bool)
                w_p = torch.ones((N_probe,), device=device, dtype=torch.float32)
                h_p = model.hidden(ids_p, cu_p, T_probe)
                l_ce = IndexedChunkedCE.apply(h_p, model.lm_head.weight, tgt_p, w_p, args.ce_chunk, gW_head)
                if mtp_head is not None and args.mtp2_weight > 0.0:
                    l_mtp = mtp_head(h_p, tgt_p, cat_p, val_p, model.embed_tokens, model.lm_head.weight, cap=args.mtp_cap)
                    l_tot = l_ce + float(args.mtp2_weight) * l_mtp
                else:
                    l_tot = l_ce
                l_tot.backward()
                torch.cuda.synchronize(device)
                peak_gb = float(torch.cuda.max_memory_allocated(device)) / float(1 << 30)
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
                if "out of memory" in str(e).lower() or isinstance(e, torch.cuda.OutOfMemoryError):
                    oom_flag = 1.0
                    peak_gb = 999.0
                    traceback.clear_frames(e.__traceback__)
                else:
                    raise
            finally:
                ids_p = cu_p = tgt_p = cat_p = val_p = w_p = h_p = l_ce = l_mtp = l_tot = None
                model.zero_grad(set_to_none=True)
                if mtp_head is not None:
                    mtp_head.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()

            if use_ddp:
                st = torch.tensor([oom_flag, peak_gb], dtype=torch.float32, device=device)
                dist.all_reduce(st, op=dist.ReduceOp.MAX)
                oom_flag, peak_gb = float(st[0].item()), float(st[1].item())
            if rank == 0:
                print(
                    f"[{tag}] VRAM probe mode={cand_mode} (bl={bl_probe}x{T_probe}): "
                    f"peak={peak_gb:.2f}GB oom={bool(oom_flag)}",
                    flush=True,
                )
            if oom_flag == 0.0 and peak_gb <= 68.0:
                chosen_mode = cand_mode
                break
        model.grad_ckpt_mode = chosen_mode
        model.use_grad_ckpt = (chosen_mode == "all")
        if rank == 0:
            print(f"[{tag}] Selected grad_ckpt_mode={chosen_mode}", flush=True)
    else:
        model.grad_ckpt_mode = "off"
        model.use_grad_ckpt = False

    loader = DP.StageLoader(
        toks=toks,
        cats=cats,
        offs=offs,
        plan=plan,
        sess_hashes=sess_hashes,
        T=cfg["seq_len"],
        global_batch=args.batch,
        rank=rank,
        world=world,
        eos_id=cfg["eos_id"],
        ctx_warmup=args.ctx_warmup,
        work_match_block=args.work_match_block,
        sliding_window=cfg["sliding_window_size"],
        seed=seed,
    )
    decay_start = max(0.05, 1.0 - float(args.wsd_decay))
    step = 0
    tokens_seen = 0
    step_times = []
    _sp_ids = ctok.encode(" ")
    blank_tok_id = int(_sp_ids[0]) if (_sp_ids and int(_sp_ids[0]) not in (int(ctok.eos_id), int(ctok.bos_id))) else (
        0 if 0 not in (int(ctok.eos_id), int(ctok.bos_id)) else 2
    )
    peak_vram_gb = 0.0
    last_loss = 0.0
    last_mtp = 0.0
    t_train0 = time.perf_counter()

    try:
        while True:
            # Synchronized wall-clock / step stopping across all DDP ranks
            elapsed = time.perf_counter() - t_train0
            if args.max_steps > 0:
                frac = float(step) / float(max(1, args.max_steps))
                done = step >= args.max_steps
            else:
                frac = min(1.0, elapsed / max(1.0, train_budget_s))
                done = elapsed >= train_budget_s
            if use_ddp:
                ctrl = [float(frac), 1 if done else 0]
                dist.broadcast_object_list(ctrl, src=0)
                frac, done = float(ctrl[0]), bool(ctrl[1])
            if done:
                break

            t_s0 = time.perf_counter()
            lr_scale, beta2, mom, d_emb, d_mlp, d_eng = lr_and_drop_schedule(
                frac=frac,
                step=step,
                warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac,
                beta2_start=args.beta2_start,
                beta2_end=args.beta2_end,
                mom_start=args.muon_mom_start,
                mom_end=args.muon_mom_end,
                emb_drop=args.emb_drop,
                mlp_drop=args.mlp_drop,
                engram_drop=args.engram_drop,
            )
            model.set_dropout(d_emb, d_mlp, d_eng)
            cat_w = category_weights_for_frac(args, frac, device)

            ids, cu, mx, tgt, cat, valid, ep = loader.next(device)
            w_tok = cat_w[cat.long()] * valid.to(torch.float32)

            if device.type == "cuda" and step == 0:
                torch.cuda.reset_peak_memory_stats(device)

            model.zero_grad(set_to_none=True)
            if mtp_head is not None:
                mtp_head.zero_grad(set_to_none=True)

            if args.ctx_blank_p > 0.0 and frac < args.anneal_start:
                blank_cur = float(args.ctx_blank_p) * max(0.0, 1.0 - frac / max(1e-6, float(args.anneal_start)))
                in_cat = torch.empty_like(cat)
                in_cat[0] = 0
                in_cat[1:] = cat[:-1]
                # Copy-safe blanking: protect tool_call/args (5,6,7), hindsight copy_src (8), and BOS/EOS boundaries
                ctx_ok = (in_cat < 5) & (ids != ctok.eos_id) & (ids != ctok.bos_id)
                flip = (torch.rand(ids.shape, device=device) < blank_cur) & ctx_ok
                ids_in = torch.where(flip, blank_tok_id, ids)
            else:
                ids_in = ids

            h = model.hidden(ids_in, cu, mx)
            if args.conf_penalty_beta > 0.0 and frac < args.anneal_start:
                beta_cur = float(args.conf_penalty_beta) * max(0.0, 1.0 - frac / max(1e-6, float(args.anneal_start)))
                conf_beta_t = torch.tensor(beta_cur, dtype=torch.float32, device=device)
            else:
                conf_beta_t = None
            loss_ce = IndexedChunkedCE.apply(h, model.lm_head.weight, tgt, w_tok, args.ce_chunk, gW_head, conf_beta_t)
            model.lm_head.weight.grad = gW_head

            # Launch async all-reduce for lm_head immediately so it overlaps with trunk backward!
            reqs = {}
            if use_ddp:
                gW_head.div_(float(world))
                reqs["head"] = [dist.all_reduce(gW_head, async_op=True)]

            if mtp_head is not None and args.mtp2_weight > 0.0:
                loss_mtp = mtp_head(h, tgt, cat, valid, model.embed_tokens, model.lm_head.weight, cap=args.mtp_cap)
                loss = loss_ce + float(args.mtp2_weight) * loss_mtp
            else:
                loss_mtp = None
                loss = loss_ce

            loss.backward()

            # Async all-reduce remaining gradient groups (muon + adam)
            if use_ddp:
                muon_reqs = []
                for p in opt.muon:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    p.grad.div_(float(world))
                    muon_reqs.append(dist.all_reduce(p.grad, async_op=True))
                reqs["muon"] = muon_reqs

                adam_reqs = []
                for p in opt.adam_params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    p.grad.div_(float(world))
                    adam_reqs.append(dist.all_reduce(p.grad, async_op=True))
                reqs["adam"] = adam_reqs

            def _wait(grp: str):
                for r in reqs.get(grp, ()):
                    r.wait()

            lr_cur = args.lr_muon * args.lr_mult * lr_scale
            adam_lr_cur = args.lr_adam * args.lr_mult * lr_scale
            fb_sc = _fball_scale_schedule(frac, args.fball_final_scale, args.wsd_decay, args.min_lr_frac)
            wd_sc = max(0.0, 1.0 - frac / max(1e-6, decay_start))
            opt.step(
                lr_cur, adam_lr_cur, momentum=mom, beta2=beta2, wait=_wait,
                fball_scale=fb_sc, wd_scale=wd_sc,
            )

            if device.type == "cuda" and step == 0:
                peak_vram_gb = float(torch.cuda.max_memory_allocated(device)) / float(1 << 30)
                if use_ddp:
                    pv_t = torch.tensor([peak_vram_gb], dtype=torch.float32, device=device)
                    dist.all_reduce(pv_t, op=dist.ReduceOp.MAX)
                    peak_vram_gb = float(pv_t.item())
                if rank == 0:
                    print(
                        f"[{tag}] Step-0 max peak VRAM: {peak_vram_gb:.2f} GB "
                        f"(grad_ckpt_mode={model.grad_ckpt_mode})",
                        flush=True,
                    )

            step += 1
            tokens_seen += int(args.batch) * int(cfg["seq_len"])
            dt = time.perf_counter() - t_s0
            if step > 2:
                step_times.append(dt)
            last_loss = float(loss_ce.detach().item())
            last_mtp = float(loss_mtp.detach().item()) if loss_mtp is not None else 0.0

            if rank == 0 and bema is not None:
                sw = max(1, int(args.swa_every))
                if (frac >= decay_start and step % sw == 0) or (frac >= 0.15 and step % (sw * 4) == 0):
                    bema.update(model, frac, decay_start, step=step)

            if rank == 0 and (step == 1 or step % max(1, args.log_every) == 0):
                med_dt = float(np.median(step_times[-20:])) if step_times else dt
                tok_s = (int(args.batch) * int(cfg["seq_len"])) / max(1e-4, med_dt)
                eng_tel = model.engram_telemetry()
                tel_str = " ".join(f"{k}={v:.3f}" for k, v in eng_tel.items()) if eng_tel else "engram=OFF"
                print(
                    f"[{tag}] step={step:5d} ep={ep} frac={frac:.3f} wall={time.perf_counter()-t_train0:6.1f}s "
                    f"loss={last_loss:.4f} mtp2={last_mtp:.4f} lr={lr_cur:.5f} b2={beta2:.4f} "
                    f"tok/s={tok_s/1e3:6.1f}k {tel_str}",
                    flush=True,
                )
    finally:
        loader.close()

    if use_ddp:
        dist.barrier()

    # Uncompile before SWA/BEMA candidate selection on rank 0
    M.uncompile_blocks()
    model.set_dropout(0.0, 0.0, 0.0)
    model.fold_surface_rows()

    best_name = "final"
    best_val = {}
    train_probe_res = {}
    cand_scores = {}

    if rank == 0:
        cands = bema.build_candidates(model) if bema is not None else {"final": FrobeniusBEMA._extract_cpu_sd(model)}
        best_bpb = float("inf")
        best_sd = cands["final"]
        if val_docs:
            for cname, csd in cands.items():
                if time.perf_counter() >= eval_deadline_s and cand_scores:
                    print(f"[{tag}] eval deadline reached; skipping remaining candidates after {list(cand_scores.keys())}", flush=True)
                    break
                model.load_state_dict(csd, strict=True)
                vres = eval_docs_bpb(
                    model, toks, cats, offs, val_docs, ctok.pb_lens, cfg["eos_id"], cfg["seq_len"], device
                )
                cand_scores[cname] = vres
                sc = vres["bpb_args"] if not math.isnan(vres["bpb_args"]) else vres["bpb_all"]
                if sc < best_bpb:
                    best_bpb = sc
                    best_name = cname
                    best_sd = csd
                    best_val = vres
            model.load_state_dict(best_sd, strict=True)
            temp_cal = {"tau": 1.0, "applied": False}
            if time.perf_counter() < eval_deadline_s:
                temp_cal = calibrate_static_temp(
                    model, toks, cats, offs, val_docs, ctok.pb_lens, cfg["eos_id"], cfg["seq_len"], device
                )
                if temp_cal.get("applied") and abs(float(temp_cal["tau"]) - 1.0) > 1e-5:
                    inv_tau = 1.0 / float(temp_cal["tau"])
                    best_sd["lm_head.weight"] = best_sd["lm_head.weight"] * inv_tau
                    with torch.no_grad():
                        model.lm_head.weight.mul_(inv_tau)
                    best_val = dict(best_val, bpb_args_cal=temp_cal["bpb_best"], tau=temp_cal["tau"])
            if train_probe and time.perf_counter() < eval_deadline_s:
                train_probe_res = eval_docs_bpb(
                    model, toks, cats, offs, train_probe, ctok.pb_lens, cfg["eos_id"], cfg["seq_len"], device
                )
        else:
            temp_cal = {"tau": 1.0, "applied": False}
        mem_gap = (
            round(best_val.get("bpb_args", float("nan")) - train_probe_res.get("bpb_args", float("nan")), 5)
            if (best_val and train_probe_res)
            else float("nan")
        )
        med_dt = float(np.median(step_times)) if step_times else 0.0
        tok_s = (int(args.batch) * int(cfg["seq_len"])) / max(1e-4, med_dt) if med_dt > 0 else 0.0
        print(
            f"[{tag}] DONE steps={step} tok={tokens_seen/1e9:.3f}B tok/s={tok_s/1e3:.1f}k "
            f"winner={best_name} tau={temp_cal.get('tau', 1.0)} val_res1_args={best_val.get('bpb_args')} "
            f"val_cal={best_val.get('bpb_args_cal', best_val.get('bpb_args'))} "
            f"train_res1_args={train_probe_res.get('bpb_args')} mem_gap={mem_gap} "
            f"cands={ {k: v['bpb_args'] for k, v in cand_scores.items()} }",
            flush=True,
        )
        summary = {
            "tag": tag,
            "seed": int(seed),
            "steps": int(step),
            "tokens_seen": int(tokens_seen),
            "train_wall_s": round(time.perf_counter() - t_start, 2),
            "tok_per_s": round(tok_s, 1),
            "peak_vram_gb": round(peak_vram_gb, 2),
            "grad_ckpt_mode": str(model.grad_ckpt_mode),
            "last_loss": round(last_loss, 5),
            "winner": best_name,
            "temp_cal": temp_cal,
            "val_res1": best_val,
            "train_res1": train_probe_res,
            "mem_gap": mem_gap,
            "candidates": cand_scores,
            "engram_telemetry": model.engram_telemetry(),
            "param_counts": model.param_counts(),
        }
        return model, best_sd, summary
    return None, None, None


# --------------------------------------------------------------- Main Entrypoint
def main():
    args = parse()
    t_wall0 = time.perf_counter()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_ddp = world > 1
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    else:
        device = torch.device("cpu")

    if use_ddp:
        dist.init_process_group(
            backend="nccl" if device.type == "cuda" else "gloo",
            timeout=datetime.timedelta(seconds=1800),
        )

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    if use_ddp:
        dist.barrier()

    total_budget_s = _resolve_total_budget_s(args)
    if clock is not None and hasattr(clock, "init"):
        try:
            clock.init()
        except Exception:
            pass

    train_dir = os.path.join(args.data, "train")
    src_toks, src_offs = DP.load_source_tokens(train_dir)
    src_tok_path = M.resolve_tokenizer_path(args.data)

    # 1. Start rank-0 async 5-field metadata scanner overlapped with BPE fit + parallel retokenization
    meta_scanner = DP.AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

    t_setup0 = time.perf_counter()
    src_dec = DP.SourceDecoder(src_tok_path)
    tok_out_path = os.path.join(args.out, "copy_tokenizer.json")
    if rank == 0:
        ctok = DP.fit_copy_tokenizer(
            src_toks, src_offs, src_dec,
            target_vocab=args.target_vocab,
            fit_docs=args.tok_fit_docs,
            seed=args.seed,
            pat_str=M.PAT_TRUE_SYM,
            max_mb=args.tok_fit_max_mb,
        )
        ctok.save(tok_out_path)
        print(
            f"[setup] CopyTikTok V={ctok.vocab_size} bos={ctok.bos_id} eos={ctok.eos_id} "
            f"sys_macros={len(ctok.system_bodies)} fitted in {time.perf_counter()-t_setup0:.1f}s",
            flush=True,
        )
    if use_ddp:
        dist.barrier()
    if rank != 0:
        ctok = M.CopyTikTok.load(tok_out_path)

    # 2. Token-balanced parallel DDP retokenization (`os.copy_file_range` merge)
    toks, offs, doc_indices, tmp_dir, retok_info = DP.retokenize_corpus_parallel(
        src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
    )

    # 3. Fast AtomicThinkMixin 9-category parallel pretagging
    tagger = DP.ToolArgsTokenTagger(ctok)
    cats, pretag_s = DP.pretag_corpus_parallel(toks, offs, tagger, ctok.eos_id, tmp_dir, rank, world, use_ddp)

    # 4. Join metadata scanner, build TM-SARS + Twin Rotation plan, pick strictly unseen-repo `val_res1` + `train_res1`
    if rank == 0:
        meta_raw, meta_s, meta_err = meta_scanner.join() if meta_scanner is not None else (None, 0.0, "no_scanner")
        if meta_raw is not None and len(doc_indices) < len(src_offs):
            res_a, rep_a, ins_a, lan_a, src_a = meta_raw
            meta = (
                res_a[doc_indices],
                [rep_a[int(i)] for i in doc_indices],
                [ins_a[int(i)] for i in doc_indices],
                [lan_a[int(i)] for i in doc_indices],
                [src_a[int(i)] for i in doc_indices],
            )
        else:
            meta = meta_raw
        prompt_hashes, sess_hashes = DP.compute_prompt_hashes(toks, offs, tagger)
        val_docs, train_probe, excl_set = DP.pick_unseen_val_and_train_probe(
            offs, meta, prompt_hashes, args.val_docs, args.seed, args.seq_len
        )
        plan = DP.TMSARSTwinPlan(
            offs, meta, prompt_hashes, excl_set, args.seq_len,
            tier_a_frac=args.tier_a_frac,
            repo_alpha=args.repo_alpha,
            res0_rel=args.res0_rel,
            dup_rel=args.dup_rel,
            seed=args.seed,
        )
        setup_s = time.perf_counter() - t_setup0
        print(
            f"[setup] retok={retok_info['retok_s']}s ({retok_info['total_toks']/1e9:.3f}B tok, {retok_info['n_docs']} docs) "
            f"pretag={pretag_s}s meta={meta_s:.1f}s (err={meta_err}) total_setup={setup_s:.1f}s | "
            f"val_res1={len(val_docs)} excl={len(excl_set)} | TM-SARS={plan.stats}",
            flush=True,
        )
        bcast = [plan, sess_hashes, val_docs, train_probe]
    else:
        bcast = [None, None, None, None]

    if use_ddp:
        dist.broadcast_object_list(bcast, src=0)
    plan, sess_hashes, val_docs, train_probe = bcast

    # 5. Compute exact per-model training wall budget
    setup_elapsed = time.perf_counter() - t_wall0
    k_ens = max(1, int(args.ensemble_k))
    avail_train_s = max(
        60.0,
        total_budget_s - setup_elapsed - float(args.score_reserve_s) - k_ens * float(args.val_reserve_s),
    )
    per_model_s = avail_train_s / float(k_ens)

    def _make_cfg(layers, inter, loop_passes, engram_layers_str):
        c = dict(M.CONFIG)
        c.update(
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            hidden=int(args.hidden),
            inter=int(inter),
            layers=int(layers),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            seq_len=int(args.seq_len),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(loop_passes),
            loop_gate_rank=int(args.loop_gate_rank),
            engram_layers=_parse_int_tuple(engram_layers_str) if args.engram else (),
            engram_table_size=int(args.engram_table_size),
            engram_num_heads=int(args.engram_heads),
            engram_head_dim=int(args.engram_head_dim),
            grad_ckpt=bool(args.grad_ckpt),
        )
        return c

    cfgs = [
        (_make_cfg(args.layers, args.inter, args.loop_passes, args.engram_layers), args.seed, "M0")
    ]
    if k_ens >= 2:
        cfgs.append((
            _make_cfg(args.model_b_layers, args.model_b_inter, args.model_b_loop_passes, args.model_b_engram_layers),
            args.seed + int(args.model_b_seed_delta),
            "M1",
        ))

    trained_models = []
    trained_sds = []
    summaries = []
    eval_deadline_s = t_wall0 + total_budget_s - float(args.score_reserve_s)
    for cfg_i, seed_i, tag_i in cfgs:
        m_i, sd_i, sum_i = train_single_model(
            cfg=cfg_i,
            seed=seed_i,
            train_budget_s=per_model_s,
            eval_deadline_s=eval_deadline_s,
            toks=toks,
            cats=cats,
            offs=offs,
            plan=plan,
            sess_hashes=sess_hashes,
            ctok=ctok,
            val_docs=val_docs,
            train_probe=train_probe,
            args=args,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            device=device,
            tag=tag_i,
        )
        if rank == 0:
            trained_models.append((cfg_i, m_i))
            trained_sds.append(sd_i)
            summaries.append(sum_i)
            if k_ens >= 2 and device.type == "cuda":
                m_i.cpu()
                torch.cuda.empty_cache()
        if k_ens >= 2:
            try:
                torch._dynamo.reset()
            except Exception:
                pass
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if use_ddp:
                dist.barrier()

    # 6. Export final artifact(s) cleanly on rank 0
    if rank == 0:
        if k_ens == 1:
            cfg0, _ = trained_models[0]
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg0, f, indent=2)
            torch.save(export_compact_state_dict(trained_sds[0]), os.path.join(args.out, "model.pt"))
            ens_info = None
        else:
            ms_gpu = [m.to(device) for _, m in trained_models]
            blend_cal = {"weights": [0.5, 0.5], "beta_geo": 0.0, "temp": 1.0, "bpb": float("nan"), "grid": {}}
            if val_docs and time.perf_counter() < eval_deadline_s:
                blend_cal = calibrate_ensemble_blend(
                    ms_gpu, toks, cats, offs, val_docs, ctok.pb_lens, ctok.eos_id, args.seq_len, device
                )
            best_w = blend_cal["weights"]
            best_bg = float(blend_cal["beta_geo"])
            best_temp = float(blend_cal["temp"])
            best_ens_bpb = blend_cal["bpb"]
            members = []
            for idx, ((cfg_i, _), sd_i) in enumerate(zip(trained_models, trained_sds)):
                fn = f"model_{idx}.pt"
                torch.save(export_compact_state_dict(sd_i), os.path.join(args.out, fn))
                members.append({"config": cfg_i, "weights": fn, "weight": best_w[idx]})
            man = {
                "members": members,
                "beta_geo": best_bg,
                "temp": best_temp,
                "val_res1_ens_args_bpb": best_ens_bpb,
                "blend_cal": blend_cal,
            }
            with open(os.path.join(args.out, "ensemble_manifest.json"), "w", encoding="utf-8") as f:
                json.dump(man, f, indent=2)
            ens_info = man
            print(
                f"[ensemble] saved K={k_ens} weights={best_w} beta_geo={best_bg} temp={best_temp} "
                f"val_res1_ens_args_bpb={best_ens_bpb}",
                flush=True,
            )

        full_summary = {
            "total_wall_s": round(time.perf_counter() - t_wall0, 2),
            "budget_s": total_budget_s,
            "setup_s": round(setup_elapsed, 2),
            "retok": retok_info,
            "pretag_s": pretag_s,
            "tm_sars": plan.stats,
            "models": summaries,
            "ensemble": ens_info,
        }
        with open(os.path.join(args.out, "train_summary.json"), "w", encoding="utf-8") as f:
            json.dump(full_summary, f, indent=2)
        print(f"[done] total_wall={full_summary['total_wall_s']}s out={args.out}", flush=True)

    if device.type == "cuda":
        torch.cuda.synchronize()
    if use_ddp:
        dist.barrier()
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
