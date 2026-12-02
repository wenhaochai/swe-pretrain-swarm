"""[A][15m] Pure-Static Unlooped `12L x 1024D` `Holo-Inkling-1x` trainer (`sr-11/exp05`, `<= 900 s`).

Group A (`GROUP_A.md` §4) pure-static (`0` hand-built copy modules, `0` TTA) `15m` architectural experiment:
  - Unlooped `12L x 1024D` `Inkling2Mini` (`Holo-Inkling-1x`) trunk (`I=2304, H=16, KV=16, ve_heads=4, hd=64`,
    `loop_num_passes=1`, `checkpoint_loop=0`, `147.95M` active non-emb params, `257.00M` total with `5` Untied VE tables):
      * `3:1` SWA-2048 : Full-32K schedule (`full_attn_every=4`; layers `3, 7, 11` Full-32K) on Hopper SM90 FA3 (`MVA`)
      * `Partial DocRoPE-32` (`0..31`, Dual-Theta `10K` sliding / `500K` full + `SSMax` + `log_scale`) +
        SM90 Triton Parallel-Scan `Holo-PPM*-32` (`32..63`, `inkling_holo.holo_scan`) + `Untied-VE AtomBridge` +
        `1-Hop KeyShift` + `LexSym` Q/K init across all `12` layers (`0..11`)
      * Unnormed Convex `LexMix-V` (`2*(1 - sig)*v_raw + 2*sig*ve`) + Gated Diagonal Self-Value Bypass
        (`2 * sigmoid(o_gate_proj(q_in)) * (attn_out + diag_beta * v)`)
      * `5` Untied Quarter-Grouped `PerHead-Surface` Token Value Embeddings (`ve_heads=4`, `ve_mode="cycle5"`)
      * Fused 396-CTA Hopper SM90 Asymmetric Sigmoid Logit Softcap (`23 * sigmoid((logits + 5) / 7.5)`)
      * Zero-spill SM90 fused Triton `_BlockAttnRes` (`4` layers/block) + Softcapped SwiGLU (`I=2304`)
  - Pre-CUDA 64-worker `IsoHomoCopyTikTok` 32K BPE + `SysBodyMacro` (`system_bodies`) + `pyarrow` `AsyncMetadataScanner`
  - Bilateral `DualSurface` (`embed` + `PerHead-VE` + `lm_head`, folded bit-exactly pre-save) + `RowEq-AdamH(4.5)`
  - 396-CTA Hopper SM90 pure-BF16 SMEM `CtxHomoConj-CE` (`cat in {0,2,3,8}`) + Unbiased `<tool_call>` MTP (`k=2, 3`)
  - Race-free single-collective `HybridMuonH` + `(16K,16)->(32K,8)` curriculum + `(1 - tau)^1.5` cooldown + Sphere-SWA.
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import datetime
import json
import math
import sys
import time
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
warnings.filterwarnings("ignore", message=".*barrier.*is using the device under current context.*")

NS_COEFFS = (3.4445, -4.7750, 2.0315)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    # Trunk geometry (`[A][15m]` default: 12L x 1024D, I=2304, H=16, KV=16, ve_heads=4, hd=64, Holo-Inkling-1x)
    ap.add_argument("--hidden", type=int, default=M.CONFIG["hidden"])
    ap.add_argument("--inter", type=int, default=M.CONFIG["inter"])
    ap.add_argument("--layers", type=int, default=M.CONFIG["layers"])
    ap.add_argument("--heads", type=int, default=M.CONFIG["heads"])
    ap.add_argument("--kv_heads", type=int, default=M.CONFIG["kv_heads"])
    ap.add_argument("--ve_heads", type=int, default=M.CONFIG["ve_heads"])
    ap.add_argument("--head_dim", type=int, default=M.CONFIG["head_dim"])
    ap.add_argument("--rope_dim", type=int, default=M.CONFIG["rope_dim"])
    ap.add_argument("--use_holo", type=int, default=int(M.CONFIG["use_holo"]))
    ap.add_argument("--ve_init_std", type=float, default=float(M.CONFIG["ve_init_std"]))
    ap.add_argument("--ve_gate_bias_init", type=float, default=float(M.CONFIG["ve_gate_bias_init"]))
    ap.add_argument("--diag_beta_init", type=float, default=float(M.CONFIG["diag_beta_init"]))
    ap.add_argument("--rope_theta", type=float, default=M.CONFIG["rope_theta"])
    ap.add_argument("--rope_theta_local", type=float, default=M.CONFIG["rope_theta_local"])
    ap.add_argument("--sliding_window_size", type=int, default=M.CONFIG["sliding_window_size"])
    ap.add_argument("--full_attn_every", type=int, default=M.CONFIG["full_attn_every"])
    ap.add_argument("--use_post_sconv", type=int, default=int(M.CONFIG["use_post_sconv"]))
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=M.CONFIG["n_layers_per_attn_res_block"])
    ap.add_argument("--loop_start", type=int, default=M.CONFIG["loop_start"])
    ap.add_argument("--loop_end", type=int, default=M.CONFIG["loop_end"])
    ap.add_argument("--num_passes", type=int, default=M.CONFIG["loop_num_passes"])
    ap.add_argument("--loop_gate_rank", type=int, default=M.CONFIG["loop_gate_rank"])
    ap.add_argument("--checkpoint_loop", type=int, default=int(M.CONFIG["checkpoint_loop"]))
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--use_head_surface", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=4.5)
    ap.add_argument("--use_pass_ve", type=int, default=1)
    ap.add_argument("--ve_mode", type=str, default="cycle5", choices=("cycle5", "pass", "shared", "single"))
    ap.add_argument("--use_ve_surface", type=int, default=1)
    ap.add_argument("--logit_softcap", type=int, default=1)
    ap.add_argument("--use_sys_body_tokens", type=int, default=1)
    ap.add_argument("--emb_drop", type=float, default=0.0)
    # Batch & constant-N_local (32,768) two-stage length curriculum: (16K,16) -> (32K,8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--stage_curriculum", type=int, default=1)
    ap.add_argument("--stage0_end", type=float, default=0.20)
    ap.add_argument("--stage1_end", type=float, default=0.35)
    ap.add_argument("--stage2_end", type=float, default=0.72)
    # Optimizer & `(1 - tau)^1.5` cooldown schedule
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.45)
    ap.add_argument("--cd_power", type=float, default=1.5)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--wd_emb", type=float, default=0.01)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--aurora_mlp", type=int, default=0)
    ap.add_argument("--radial_brake", type=float, default=0.0)
    # Within-Repo PPS & Sharded Packing (`15m` resolved-weighted stratification)
    ap.add_argument("--tier_a_frac", type=float, default=0.78)
    ap.add_argument("--repo_alpha", type=float, default=0.45)
    ap.add_argument("--res0_rel", type=float, default=0.20)
    ap.add_argument("--dup_rel", type=float, default=0.25)
    ap.add_argument("--stratify_shards", type=int, default=8)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=8192)
    ap.add_argument("--work_match_block", type=int, default=32)
    ap.add_argument("--meta_timeout_s", type=float, default=240.0)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.72)
    # Tokenizer fit & retok
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=3200)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=110.0)
    # Proper-scoring role weights + CtxHomoConj-CE + Detached `<tool_call>` MTP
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
    # CE kernel + Holdout / SWA / BEMA + Wall-clock target (`[A][15m]` total <= 900s: ~792s train + ~38s score)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--holdout_docs", type=int, default=32)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_every", type=int, default=4)
    ap.add_argument("--swa_wide_start", type=float, default=0.75)
    ap.add_argument("--bema_start", type=float, default=0.78)
    ap.add_argument("--swa_tight_start", type=float, default=0.88)
    ap.add_argument("--bema_decay", type=float, default=0.96)
    ap.add_argument("--bema_beta", type=float, default=0.25)
    ap.add_argument("--target_train_wall", type=float, default=792.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=25)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def newton_schulz(G: torch.Tensor, steps: int = 5, eps: float = 1e-5) -> torch.Tensor:
    """Batched quintic Newton-Schulz (`G: [n, r, c]` with `r <= c`), using BF16 Tensor Cores on CUDA."""
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    if G.is_cuda:
        X = X.to(torch.bfloat16)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.float()


def aurora_polar_update(G: torch.Tensor, is_mlp_group: bool = False) -> torch.Tensor:
    """Aurora (`Dewulf et al. 2026`): Stiefel -> Oblique neuron-column balance (`dim=-2`) -> 1-step Stiefel retraction."""
    O = newton_schulz(G, steps=5)
    if not is_mlp_group:
        return O
    col_rms = O.pow(2).mean(dim=-2, keepdim=True).sqrt().clamp(min=1e-8)
    X = O / col_rms
    X = X / torch.linalg.matrix_norm(X, keepdim=True).clamp(min=1e-7)
    if G.is_cuda:
        X = X.to(torch.bfloat16)
    a, b, c = NS_COEFFS
    A = X @ X.mT
    X = a * X + (b * A + c * (A @ A)) @ X
    return X.float()


def norm_preserving(P: torch.Tensor, U: torch.Tensor, lr: float) -> torch.Tensor:
    """Frobenius-sphere norm-preserving update per matrix (`P: [n, r, c]`)."""
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * (pn / un)
    return newp * (pn / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10))


def clip_grads_(grads, max_norm: float) -> float:
    if not grads:
        return 0.0
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    scale = torch.clamp(max_norm / norm.clamp(min=1e-12), max=1.0)
    torch._foreach_mul_(grads, scale)
    return float(norm.item())


class HybridMuonH:
    """Race-free looped-trunk `MuonH` + `AdamH(lm_head)` + decoupled `AdamW(embed + 1D/3D)`
    with single flat-buffer post-backward `all_reduce` and Multi-Horizon Frobenius-Sphere SWA/BEMA.
    """

    def __init__(
        self,
        model: M.Inkling2Mini,
        wd_emb: float = 0.03,
        momentum: float = 0.95,
        beta1: float = 0.9,
        beta2: float = 0.98,
        eps: float = 1e-20,
        max_grad_norm: float = 1.0,
        aurora_mlp: bool = False,
        radial_brake: float = 0.0,
        head_row_eq: float = 0.0,
    ):
        self.model = model
        self.base_m = float(momentum)
        self.b1 = float(beta1)
        self.b2 = float(beta2)
        self.eps = float(eps)
        self.mgn = float(max_grad_norm)
        self.aurora_mlp = bool(aurora_mlp)
        self.radial_brake = float(radial_brake)
        self.head_row_eq = float(head_row_eq)

        self.head = model.lm_head.weight
        s1_priv = max(1, self.head.shape[1] // 2)
        self.h_priv_r0 = float(self.head[:, :s1_priv].detach().float().norm(dim=1).mean().item())
        self.muon = []
        self.muon_is_mlp = []
        for blk in model.layers:
            for name, p in blk.named_parameters():
                if p.ndim == 2:
                    self.muon.append(p)
                    self.muon_is_mlp.append(("gate_proj" in name) or ("up_proj" in name) or ("down_proj" in name))
        muon_ids = {id(p) for p in self.muon}
        self.emb_params = [model.embed.weight]
        if getattr(model, "ve_embeds", None) is not None:
            self.emb_params.extend([e.weight for e in model.ve_embeds])
        emb_ids = {id(p) for p in self.emb_params}
        self.other_adam = [
            p for p in model.parameters()
            if (id(p) != id(self.head)) and (id(p) not in emb_ids) and (id(p) not in muon_ids)
        ]
        self.adam_params = self.emb_params + self.other_adam

        all_p = list(model.parameters())
        assert sum(p.numel() for p in self.muon + [self.head] + self.adam_params) == sum(p.numel() for p in all_p)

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
        self.groups = {}
        for i, p in enumerate(self.muon):
            key = (tuple(sorted(p.shape)), bool(self.muon_is_mlp[i]) if self.aurora_mlp else False)
            self.groups.setdefault(key, []).append(i)

        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        self.t = 0
        self.cum_b1_h = 1.0
        self.cum_b2_h = 1.0

        use_fused = self.head.is_cuda
        self.adam = torch.optim.AdamW(
            [
                {"params": self.emb_params, "weight_decay": float(wd_emb)},
                {"params": self.other_adam, "weight_decay": 0.0},
            ],
            lr=0.0,
            betas=(self.b1, self.b2),
            eps=1e-16,
            fused=use_fused,
        )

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
        self.h_mu.zero_()
        self.h_nu.zero_()
        self.t = 0
        self.cum_b1_h = 1.0
        self.cum_b2_h = 1.0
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

        b2_cur = self.b2 + (0.985 - self.b2) * float(mom_cd_frac)
        self.cum_b1_h *= self.b1
        self.cum_b2_h *= b2_cur
        bc1 = max(1e-8, 1.0 - self.cum_b1_h)
        bc2 = max(1e-8, 1.0 - self.cum_b2_h)
        gh = g_head_fp32[:self.head.shape[0]]
        stats["gnorm_head"] = clip_grads_([gh], self.mgn)
        self.h_mu.lerp_(gh, 1.0 - self.b1)
        self.h_nu.mul_(b2_cur).addcmul_(gh, gh, value=1.0 - b2_cur)
        u_h = (self.h_mu / bc1) / ((self.h_nu / bc2).sqrt() + self.eps)
        if self.head_row_eq > 0.0:
            s1_priv = max(1, self.head.shape[1] // 2)
            w_priv = self.head[:, :s1_priv].float()
            r_row = w_priv.norm(dim=1, keepdim=True).clamp(min=1e-8)
            row_eq_scale = self.head_row_eq * (1.0 - 0.5 * float(mom_cd_frac))
            u_h[:, :s1_priv].add_(w_priv * (row_eq_scale * (1.0 - self.h_priv_r0 / r_row)))
        self.head.copy_(norm_preserving(self.head[None], u_h[None], lr)[0])

        if trunk_work is not None:
            trunk_work.wait()

        warm_m = min(1.0, float(self.t) / 120.0)
        m_base_t = 0.85 + (self.base_m - 0.85) * warm_m
        m_cur = m_base_t - (m_base_t - 0.88) * float(mom_cd_frac)

        g_m = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_grads_(g_m, self.mgn)
        if self.radial_brake > 0.0:
            rb = self.radial_brake
            for p, g, b in zip(self.muon, g_m, self.buf):
                pn2 = p.pow(2).sum().clamp(min=1e-12)
                g.sub_(p, alpha=float((g * p).sum() / pn2))
                b.sub_(p, alpha=float(rb * (b * p).sum() / pn2))
        torch._foreach_mul_(self.buf, m_cur)
        torch._foreach_add_(self.buf, g_m)
        upd = torch._foreach_mul(self.buf, m_cur)
        torch._foreach_add_(upd, g_m)
        for (_, is_mlp_grp), idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            O = aurora_polar_update(U, is_mlp_group=is_mlp_grp) if is_mlp_grp else newton_schulz(U)
            newP = norm_preserving(P, O, lr)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)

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
        assert self.final_snap is not None
        if name == "final":
            for p, f in zip(self.all_params, self.final_snap):
                p.copy_(f)
            return True

        if name in ("swa_tight", "blend_50_tight", "blend_75_tight"):
            if self.swa_tight_sum is None or self.swa_tight_n < 2:
                return False
            inv_n = 1.0 / float(self.swa_tight_n)
            for p, s, f, is_sph in zip(self.all_params, self.swa_tight_sum, self.final_snap, self.sphere_mask):
                cand = s * inv_n
                if name == "blend_50_tight":
                    cand = 0.5 * f + 0.5 * cand
                elif name == "blend_75_tight":
                    cand = 0.25 * f + 0.75 * cand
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
    """Builds fixed-shape (`T_eval`) `<eos>`-padded unseen-repo `<tool_args>` windows sharded longest-first."""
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

    specs.sort(key=lambda x: -x[1])
    my_wins = []
    for sf_w, L_orig, w_ids_l, w_sm_np in specs[rank::world]:
        arr = np.full(T_eval, int(ctok.bos_id), dtype=np.int64)
        arr[:L_orig] = w_ids_l
        DP._pad_tail_2048(arr, L_orig, T_eval, int(eos_id))
        cu_np, mx = DP.doc_boundaries_np(arr[None, :], eos_id=int(eos_id))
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
    model: M.Inkling2Mini,
    my_wins: list,
    total_arg_bytes: float,
    device: torch.device,
    use_ddp: bool,
    world: int,
    num_passes: int | None = None,
    temps: tuple | None = None,
):
    if total_arg_bytes <= 0.0:
        return (float("nan"), {}) if temps is not None else float("nan")
    was_train = model.training
    model.eval()
    ln2 = math.log(2.0)
    t_list = list(temps) if temps else [1.0]
    bits_acc = torch.zeros(len(t_list), dtype=torch.float64, device=device)
    act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    W_h = model.lm_head_weight().to(act_dt)
    use_sc = bool(model.c.get("logit_softcap", False))
    with M.eager_blocks():
        for sf_w, L_orig, ids_gpu, cu_gpu, mx, sm_gpu in my_wins:
            h_w = model.hidden(ids_gpu, cu_gpu, mx, num_passes=num_passes)
            h_sel = h_w[sf_w - 1:L_orig - 1][sm_gpu]
            tgt_sel = ids_gpu[sf_w:L_orig][sm_gpu]
            if h_sel.shape[0] > 0:
                lg = (h_sel.to(act_dt) @ W_h.t()).float()
                if use_sc:
                    lg = 23.0 * torch.sigmoid((lg + 5.0) * (1.0 / 7.5))
                for ti, tmp in enumerate(t_list):
                    lg_t = lg if tmp == 1.0 else (lg * (1.0 / float(tmp)))
                    bits_acc[ti] += (F.cross_entropy(lg_t, tgt_sel, reduction="sum") / ln2).double()
    if use_ddp and world > 1:
        dist.all_reduce(bits_acc, op=dist.ReduceOp.SUM)
    if was_train:
        model.train()
    if temps is not None:
        t_map = {f"{tmp:.2f}": round(float(bits_acc[i].item() / total_arg_bytes), 6) for i, tmp in enumerate(t_list)}
        idx1 = t_list.index(1.0) if 1.0 in t_list else 0
        return float(bits_acc[idx1].item() / total_arg_bytes), t_map
    return float(bits_acc[0].item() / total_arg_bytes)


def _append_jsonl(path: str, row: dict):
    with open(path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(row) + "\n")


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
        # 1. Pre-CUDA 64-worker fused BPE fit + retokenization + 9-cat transducer pre-tagging
        (
            tok_src_path, src_toks, src_offs, src_dec, ctok, tagger,
            toks, cats_mmap, offs, doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, retok_tmp_dir, retok_stats,
        ) = DP.run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)
        t_tok_fit = float(retok_stats["tok_fit_s"])

        # 2. Initialize CUDA + NCCL AFTER forked CPU workers have exited cleanly
        if use_ddp:
            if torch.cuda.is_available():
                local_rank = int(os.environ["LOCAL_RANK"])
                torch.cuda.set_device(local_rank)
                device = torch.device("cuda", local_rank)
                dist.init_process_group(
                    "nccl",
                    device_id=device,
                    timeout=datetime.timedelta(seconds=180),
                )
            else:
                dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=180))
                device = torch.device("cpu")
            rank, world = dist.get_rank(), dist.get_world_size()
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        train_curve_path = os.path.join(args.out, "train_curve.jsonl")
        val_curve_path = os.path.join(args.out, "val_curve.jsonl")
        if rank == 0:
            ready_flag = os.path.join(args.out, "_setup_ready.json")
            for p_rm in (ready_flag, train_curve_path, val_curve_path):
                if os.path.exists(p_rm):
                    try:
                        os.unlink(p_rm)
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
            shard_of, _, eff_shards = DP.assign_shards_from_prompt_hashes(
                prompt_hashes, args.stratify_shards, args.seed + 1000
            )
            raw_meta, meta_s, meta_err = meta_scanner.try_join(
                max_wait_s=(2.0 if smoke_mode else 12.0), force_kill=True
            )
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

            _, val_eval_docs, train_excl_set = DP.split_and_guard_holdout_docs(
                offs, active_meta, prompt_hashes, 0, k_val_eval, args.seed, args.seq_len
            )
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
            bcast_obj = [p_inc, repo_ids, shard_of, int(eff_shards), val_eval_docs, sel_stats, float(meta_s), meta_err]
        else:
            bcast_obj = [None] * 8

        if use_ddp:
            dist.broadcast_object_list(bcast_obj, src=0)
        p_inc, repo_ids, shard_of, eff_shards, val_eval_docs, sel_stats, meta_s, meta_err = bcast_obj
        train_excl_set = set(int(x) for x in val_eval_docs)
        resampler = DP.GoldenEpochResampler(p_inc, repo_ids, train_excl_set, args.seed + 2026)

        holdout_texts = []
        for d_idx in val_eval_docs:
            src_i = int(doc_indices[int(d_idx)])
            s_txt, _, _ = src_dec.decode_body(src_toks, int(src_offs[src_i, 0]), int(src_offs[src_i, 1]))
            if s_txt:
                holdout_texts.append(s_txt)

        # 4. Constant-N_local length curriculum (`N_local=32768`: `(8K,32) -> (16K,16) -> (32K,8)` at `stage_curriculum=2`)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world) if world > 1 else max(1, int(args.batch))
        if int(args.stage_curriculum) >= 2 and T_final >= 512 and not smoke_mode:
            T0 = max(128, T_final // 4)
            B0 = B_final * 4
            T1 = max(256, T_final // 2)
            B1 = B_final * 2
            stages = [
                (T0, B0, float(args.stage0_end)),
                (T1, B1, float(args.stage1_end)),
                (T_final, B_final, 2.0),
            ]
        elif int(args.stage_curriculum) == 1 and T_final >= 256 and not smoke_mode:
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            stages = [
                (T1, B1, float(args.stage1_end)),
                (T_final, B_final, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        max_local_toks = max(max(1, B_s // world) * T_s for (T_s, B_s, _) in stages)

        full_every = max(1, int(args.full_attn_every))
        layer_windows = [
            -1 if (i + 1) % full_every == 0 else int(args.sliding_window_size)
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

        # 5. Instantiate Unlooped/Looped Inkling2Mini + DualSurface + Untied VE + Softcap + HybridMuonH + MTP + SMEM CE
        ckpt_loop = (int(args.hidden) >= 1024) if int(args.checkpoint_loop) < 0 else bool(args.checkpoint_loop)
        use_surf = int(args.use_surface_emb) > 0
        use_head_surf = int(args.use_head_surface) > 0
        use_pass_ve = int(args.use_pass_ve) > 0
        use_ve_surf = (int(args.use_ve_surface) > 0) and use_surf
        use_softcap = int(args.logit_softcap) > 0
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
            ve_heads=int(args.ve_heads),
            head_dim=int(args.head_dim),
            rope_dim=int(args.rope_dim),
            use_holo=bool(int(args.use_holo)),
            ve_init_std=float(args.ve_init_std),
            ve_gate_bias_init=float(args.ve_gate_bias_init),
            diag_beta_init=float(args.diag_beta_init),
            rope_theta=float(args.rope_theta),
            rope_theta_local=float(args.rope_theta_local),
            sliding_window_size=int(args.sliding_window_size),
            full_attn_every=full_every,
            use_post_sconv=bool(int(args.use_post_sconv)),
            n_layers_per_attn_res_block=int(args.n_layers_per_attn_res_block),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.num_passes),
            loop_gate_rank=int(args.loop_gate_rank),
            use_surface=use_surf,
            use_head_surface=use_head_surf,
            use_pass_ve=use_pass_ve,
            ve_mode=str(args.ve_mode),
            use_ve_surface=use_ve_surf,
            logit_softcap=use_softcap,
            checkpoint_loop=bool(ckpt_loop),
            seq_len=T_final,
        )
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)
        model.emb_drop_p = float(args.emb_drop)
        if use_surf or use_head_surf or (use_pass_ve and use_ve_surf):
            surf_specials = (
                *ctok.special_tokens.values(),
                *ctok.system_bodies.values(),
                ctok.bos_id,
                ctok.eos_id,
            )
            srows = lexical.surface_rows(ctok.pb, tagger.canon_lut, surf_specials)
            model.surface_rows = srows.to(device)
            if use_surf:
                lexical.zero_non_owner_(model.embed.weight, model.surface_rows)
            if use_head_surf:
                lexical.zero_non_owner_(model.lm_head.weight, model.surface_rows)
            if use_pass_ve and use_ve_surf and model.ve_embeds is not None:
                for ve_tab in model.ve_embeds:
                    lexical.zero_non_owner_per_head_(
                        ve_tab.weight, model.surface_rows, mcfg["ve_heads"], mcfg["head_dim"]
                    )
            if rank == 0:
                cards = [int(torch.unique(srows[:, i]).numel()) for i in range(3)]
                print(
                    f"[lexical] surface_rows active cardinalities={cards} "
                    f"(in={use_surf}, head={use_head_surf}, row_eq={args.head_row_eq}, "
                    f"ve={use_pass_ve and use_ve_surf}, ve_heads={mcfg['ve_heads']}, "
                    f"ve_mode={args.ve_mode}, holo={mcfg['use_holo']}, sys_bodies={len(ctok.system_bodies)})",
                    flush=True,
                )

        if device.type == "cuda":
            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
        else:
            fa3_glob, fa3_win = False, False

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size, use_softcap)] = None
        smem_ok = CK.verify_dense_bf16_ce(
            ctok.vocab_size, mcfg["hidden"], device, use_softcap=use_softcap
        ) if args.smem_ce else False

        if args.compile and device.type == "cuda":
            torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
            M.compile_blocks()

        opt = HybridMuonH(
            model,
            wd_emb=float(args.wd_emb),
            max_grad_norm=float(args.max_grad_norm),
            aurora_mlp=bool(args.aurora_mlp),
            radial_brake=float(args.radial_brake),
            head_row_eq=(float(args.head_row_eq) if use_head_surf else 0.0),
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
        # Context-only HomoConj-CE (`cat in {0, 2, 3, 8}`): teaches raw<->JSON-escaped lexical equivalence on unscored
        # context without corrupting Bayes-optimal probability calibration on `<tool_args>` (`cat in {6, 7, 9}`).
        conj_cat_lut = torch.tensor(
            [True, False, True, True, False, False, False, False, True, False],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = bool(tagger.conj_stats.get("n_train_conj", 0) > 0 and args.beta_conj_max > 0.0)
        args_stats_out = [None, None]
        head_works = []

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

            p_cal = min(1.0, max(0.0, (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)))
            w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
            w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
            stg12_scale = 1.0 - p_cal

            conj_scale = (
                1.0
                if t_frac <= args.anneal_start
                else max(0.0, min(1.0, (0.92 - t_frac) / max(1e-6, 0.92 - args.anneal_start)))
            )
            beta_conj_cur = (args.beta_conj_max * conj_scale) if (has_conj_vocab and t_frac < 0.92) else 0.0
            lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
            lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
            emb_drop_cur = float(args.emb_drop) * stg12_scale
            return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, emb_drop_cur

        def run_step(batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float, t_frac_cur: float):
            ids, cu, mx, tgt, cat_tgt, valid = batch_tuple
            vf = valid.to(torch.float32)
            cat_idx = cat_tgt.long()
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, emb_drop_cur = compute_aux_schedules(
                t_frac_cur, af_cur
            )
            model.emb_drop_p = emb_drop_cur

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
                    key2 = torch.where(w2_cand > 0.0, w2_cand + 1e-4 * torch.rand_like(w2_cand), w2_cand)
                    idx2 = torch.topk(key2, k=k2, largest=True, sorted=False).indices
                    w2_sel = w2_cand.index_select(0, idx2)
                    w2_sum = w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap, N_loc - 2)
                    key3 = torch.where(w3_cand > 0.0, w3_cand + 1e-4 * torch.rand_like(w3_cand), w3_cand)
                    idx3 = torch.topk(key3, k=k3, largest=True, sorted=False).indices
                    w3_sel = w3_cand.index_select(0, idx3)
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
            W_act = model.lm_head_weight().detach().to(act_dt)
            head_srows = model.surface_rows if model.use_head_surface else None

            loss_main = CK.FusedDenseBF16CE.apply(
                h, W_act, tgt, w_tot, a_mask,
                w_stats[0], w_work, 1.0, ce_ws, None, head_works, args_stats_out,
                conj_tgt, beta_conj_cur, True, use_softcap, head_srows,
            )

            total_loss = loss_main
            if mtp_active:
                emb_det = model.embed_lookup(tgt).detach().to(h.dtype)
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = emb_det.index_select(0, idx2)
                    z2 = mtp_mod.head2(h2_in, e1_2).to(act_dt)
                    tgt2 = tgt.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_act, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, use_softcap, None,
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
                        None, 0.0, False, use_softcap, None,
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

        # 7. Unclocked compile/kernel/allocator warmup at peak Stage-3 `max_seqlen` + Stage-1 shape (`lr=0.0`)
        init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
        n_warm = 2 if (args.compile and device.type == "cuda") else (1 if device.type == "cuda" else 0)
        if n_warm > 0:
            warm_loader = DP.StageLoader(
                toks, cats_mmap, stages[0][0], stages[0][1], rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
            )
            for w_i in range(n_warm):
                b_warm = warm_loader.next(device)
                if w_i == 0 and device.type == "cuda" and len(stages) > 1:
                    ids_w, _, _, tgt_w, cat_w, val_w = b_warm
                    n_w = int(ids_w.numel())
                    cu_peak = torch.tensor([0, n_w], dtype=torch.int32, device=device)
                    b_warm = (ids_w, cu_peak, min(T_final, n_w), tgt_w, cat_w, val_w)
                run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.05)
            warm_loader.stop()
            model.load_state_dict(init_sd)
            if use_mtp and init_mtp_sd is not None:
                mtp_mod.load_state_dict(init_mtp_sd)
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
            opt.reset_state()
            opt.zero_grads()
        del init_sd
        if init_mtp_sd is not None:
            del init_mtp_sd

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
        peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0
        if rank == 0:
            n_mtp_p = sum(p.numel() for p in mtp_params)
            print(
                f"[setup] wall={time.perf_counter()-t_wall0:.1f}s tok_fit={t_tok_fit:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s ({retok_stats['n_docs']}/{retok_stats['n_total_docs']} docs, "
                f"{retok_stats['total_toks']/1e9:.3f}B toks) meta={meta_s:.1f}s(err={meta_err}) "
                f"V={ctok.vocab_size} params={pcounts['total_params']/1e6:.2f}M "
                f"(non_emb={pcounts['non_embed_params']/1e6:.2f}M, logical_non_emb={pcounts['logical_non_embed_activations']/1e6:.2f}M, "
                f"+mtp={n_mtp_p/1e6:.2f}M) FA3=(glob={fa3_glob},win={fa3_win}) smem_ce={smem_ok} "
                f"conj_n={tagger.conj_stats.get('n_train_conj', 0)} ckpt_loop={ckpt_loop} peak_vram={peak_vram_gb:.2f}GB "
                f"holdout=(docs={n_holdout_valid},wins={n_holdout_wins},bytes={int(holdout_arg_bytes)}) "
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
            budget_s = min(raw_budget_s, max(20.0, float(args.target_train_wall) - wall_so_far - 8.0))
        else:
            budget_s = min(raw_budget_s, max(60.0, raw_budget_s - wall_so_far - 600.0)) if math.isfinite(raw_budget_s) else 720.0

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
            1, 200_000_000, 400_000_000, 600_000_000, 900_000_000,
            1_300_000_000, 1_800_000_000, 2_400_000_000, 3_200_000_000,
        ]
        if smoke_mode:
            milestones_tok = [1]
        next_ms_idx = 0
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
                loss_val = float(loss_main.item())
                if rank == 0:
                    tok_s = total_tokens_seen / max(1e-3, elapsed_s)
                    print(
                        f"[step {step:4d}] clk={elapsed_s:6.1f}s lw={loop_wall_s:6.1f}s ({t_frac*100:4.1f}%) "
                        f"toks={total_tokens_seen/1e6:6.1f}M ({tok_s/1e3:5.1f}k tok/s) loss={loss_val:.4f} "
                        f"train_ta_bpb={ta_bpb:.4f} lr={lr_cur:.5f} gM={st['gnorm_muon']:.2f} gH={st['gnorm_head']:.2f}",
                        flush=True,
                    )
                    _append_jsonl(train_curve_path, {
                        "step": int(step),
                        "train_seconds": round(elapsed_s, 3),
                        "train_loss": round(loss_val, 6),
                        "tokens": int(total_tokens_seen),
                    })

            hit_ms = (
                next_ms_idx < len(milestones_tok) and total_tokens_seen >= milestones_tok[next_ms_idx]
            )
            hit_eq_step = (not smoke_mode) and (step == 3349)
            if (hit_ms or hit_eq_step) and holdout_arg_bytes > 0:
                ms_target = int(total_tokens_seen)
                while next_ms_idx < len(milestones_tok) and total_tokens_seen >= milestones_tok[next_ms_idx]:
                    ms_target = milestones_tok[next_ms_idx]
                    next_ms_idx += 1
                ms_bpb = eval_holdout_bpb(model, holdout_wins, holdout_arg_bytes, device, use_ddp, world)
                lw_after_ms = time.perf_counter() - t_loop0
                lwm_t = torch.tensor([lw_after_ms], dtype=torch.float32, device=device)
                if use_ddp and world > 1:
                    dist.broadcast(lwm_t, src=0)
                loop_wall_s = float(lwm_t.item())
                rec_ms = {
                    "step": int(step),
                    "tokens": int(total_tokens_seen),
                    "milestone_tokens": int(ms_target),
                    "clock_s": round(elapsed_s, 2),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "holdout_bpb_tool_args": round(ms_bpb, 6),
                }
                curve_log.append(rec_ms)
                if rank == 0:
                    print(
                        f"[curve] step={step} toks={total_tokens_seen/1e6:.1f}M "
                        f"clock={elapsed_s:.1f}s holdout_ta_bpb={ms_bpb:.5f}",
                        flush=True,
                    )
                    _append_jsonl(val_curve_path, {
                        "step": int(step),
                        "train_seconds": round(elapsed_s, 3),
                        "bits": round(ms_bpb * holdout_arg_bytes, 4),
                        "bytes": int(round(holdout_arg_bytes)),
                        "agentic_bpb": round(ms_bpb, 6),
                    })

            if (not keep_going) or (loop_wall_s >= budget_s):
                break

            t_frac_next = loop_wall_s / max(1.0, budget_s)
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

        # Hard post-loop wall-clock ceiling so checkpoint save NEVER gets clipped
        post_deadline = (
            t_wall0 + float(args.target_train_wall) + 6.0
            if args.target_train_wall > 0.0
            else (t_wall0 + raw_budget_s - 420.0 if math.isfinite(raw_budget_s) else float("inf"))
        )

        # 9. Multi-Horizon Frobenius-Sphere SWA / BEMA Selection on Unseen-Repo Holdout
        M.uncompile_blocks()
        model.emb_drop_p = 0.0
        model.eval()
        swa_info = {
            "enabled": bool(args.swa_enable),
            "wide_n": int(opt.swa_wide_n),
            "tight_n": int(opt.swa_tight_n),
            "bema_n": int(opt.bema_n),
            "chosen": "final",
            "scores": {},
        }
        temp_curve = {}
        if args.swa_enable and holdout_arg_bytes > 0:
            t_swa0 = time.perf_counter()
            opt.snapshot_final()
            cand_names = ("final", "blend_50_tight", "blend_75_tight", "swa_tight", "swa_wide", "bema_tight")
            best_name = "final"
            best_bpb = float("inf")
            final_bpb = float("inf")
            for cname in cand_names:
                rem_t = torch.tensor([post_deadline - time.perf_counter()], dtype=torch.float32, device=device)
                if use_ddp and world > 1:
                    dist.broadcast(rem_t, src=0)
                if cname != "final" and not smoke_mode and float(rem_t.item()) < 6.0:
                    break
                if opt.load_candidate(cname, bema_beta=float(args.bema_beta)):
                    if cname == "final":
                        cbpb, temp_curve = eval_holdout_bpb(
                            model, holdout_wins, holdout_arg_bytes, device, use_ddp, world,
                            temps=(0.94, 0.97, 1.00, 1.03, 1.06),
                        )
                    else:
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
                print(
                    f"[swa_bema] chosen={best_name} gain={swa_info['gain_vs_final']:+.5f} "
                    f"scores={swa_info['scores']} temps_final={temp_curve} ({swa_info['eval_s']:.2f}s)",
                    flush=True,
                )
                if math.isfinite(best_bpb):
                    _append_jsonl(val_curve_path, {
                        "step": int(step),
                        "train_seconds": round(elapsed_s, 3),
                        "bits": round(best_bpb * holdout_arg_bytes, 4),
                        "bytes": int(round(holdout_arg_bytes)),
                        "agentic_bpb": round(best_bpb, 6),
                        "tag": f"swa_{best_name}",
                    })
        opt.free_tail_buffers()

        # 10. Looped-Depth Diagnostic Curve (`num_passes in {1, 2, 3, 4}`) when `loop_num_passes > 1`
        loop_pass_curve = {}
        rem_lp = torch.tensor([post_deadline - time.perf_counter()], dtype=torch.float32, device=device)
        if use_ddp and world > 1:
            dist.broadcast(rem_lp, src=0)
        if int(mcfg["loop_num_passes"]) > 1 and holdout_arg_bytes > 0 and (smoke_mode or float(rem_lp.item()) >= 6.0):
            t_lp0 = time.perf_counter()
            pass_grid = (1, int(mcfg["loop_num_passes"])) if smoke_mode else (1, 2, 3, 4)
            for np_i in pass_grid:
                pbpb = eval_holdout_bpb(model, holdout_wins, holdout_arg_bytes, device, use_ddp, world, num_passes=np_i)
                loop_pass_curve[str(np_i)] = round(pbpb, 6)
            if rank == 0:
                print(
                    f"[loop_passes] holdout_ta_bpb={loop_pass_curve} "
                    f"(saved num_passes={mcfg['loop_num_passes']}, {time.perf_counter()-t_lp0:.2f}s)",
                    flush=True,
                )

        # 11. Fold compile-away SurfaceEmbedding into `embed.weight` (`0 ms` scoring overhead!) & Save Checkpoint
        model.fold_surface_into_embed()
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()
            dist.destroy_process_group()

        total_wall_s = time.perf_counter() - t_wall0
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            saved_mcfg = dict(model.c)
            saved_mcfg["use_surface"] = False
            saved_mcfg["use_ve_surface"] = False
            saved_mcfg["use_head_surface"] = False
            cfg_out = {
                "model": saved_mcfg,
                "eval": {
                    "num_passes": int(mcfg["loop_num_passes"]),
                    "temperature": 1.0,
                },
                "tokenizer_path": tok_src_path,
                "custom_tokenizer": "custom_tokenizer.json",
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            train_meta = {
                "arch": "Inkling1x_12Lx1024D_FA3_KVsconv_VE5_Softcap_DualSurface",
                "seed": int(args.seed),
                "steps": int(step),
                "tokens_seen": int(total_tokens_seen),
                "clock_seconds": round(elapsed_s, 3),
                "train_wall_seconds": round(total_wall_s, 3),
                "peak_vram_gb": round(peak_vram_gb, 3),
                "aurora_mlp": bool(args.aurora_mlp),
                "radial_brake": float(args.radial_brake),
                "param_counts": pcounts,
                "fa3_global": bool(fa3_glob),
                "fa3_window": bool(fa3_win),
                "smem_ce": bool(smem_ok),
                "conj_stats": tagger.conj_stats,
                "stage_log": stage_log,
                "curve_log": curve_log,
                "swa_bema": swa_info,
                "temp_curve": temp_curve,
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
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        DP._cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            try:
                if _run_ok:
                    dist.barrier()
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    _run_main()
