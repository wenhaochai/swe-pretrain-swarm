"""exp05: 6h Heterogeneous Zero-Pad K=2 Probability Ensemble (deep24-3x 495M + wide16-4x 403M = 898M, both D=1024 100% Triton)
+ Compile-Away SurfaceEmbedding (MTP embed_tokens fix) + Multi-Epoch Cooldown-Annealed Embed/Head Dropout & Embed WD
+ Bug-Free GoldenEpochResampler + ctx_warmup=128 Orphan-Copy Damping + 5-Arm Decoupled Spherical SWA [0.84..1.00]
+ Gentle Chunk-512/256 SwiGLU+Clean-3TS DynEval (h_static preserved) + T1=1.40 Wolpert 2-Stage OOS SessionPointerV2
+ Pure-FP32 lm_head Parity + Disjoint-Holdout Ensemble Mixture Calibration + Ensemble RenderCopy-V2 (doc_start/t2/user_saw_resp).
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
import cuda_kernels as CK
import data_pipeline as DP
import ensemble_cal as EC
import lexical as LEX
import model as M
import optim_zero1 as OZ
import pointer_v2 as P2
import rendercopy as RC

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_members", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    # Base (Member 0: deep24-3x 495M) architecture overrides; Member 1 (wide16-4x 403M) scales from these when smoke-testing
    ap.add_argument("--layers", type=int, default=24)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--global_shift_nope", type=int, default=1)
    ap.add_argument("--diag_beta_low", type=float, default=0.05)
    ap.add_argument("--diag_beta_high", type=float, default=0.80)
    ap.add_argument("--use_ctw_isocopy", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_ssmax", type=int, default=0)
    ap.add_argument("--use_ptr_sink", type=int, default=0)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    ap.add_argument("--use_surface_embed", type=int, default=1)
    # Progressive context + WSD + MomCooldown + Tight Cooldown SWA
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.10)
    ap.add_argument("--stage2_end", type=float, default=0.65)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.55)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.84)
    ap.add_argument("--swa_every", type=int, default=20)
    # Data pipeline / Tokenizer
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--meta_timeout_s", type=float, default=90.0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=150.0)
    # 9-Category loss weights + HomoConj-CE + TF-MTP-{2,3}
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.22)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.72)
    ap.add_argument("--anneal_min", type=float, default=0.18)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    # Kernels & Post-trunk Calibration / Ensemble
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--holdout_docs_total", type=int, default=144)
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    ap.add_argument("--fit_pointer", type=int, default=1)
    ap.add_argument("--pointer_train_docs", type=int, default=256)
    ap.add_argument("--fit_rendercopy", type=int, default=1)
    ap.add_argument("--rendercopy_min_gain", type=float, default=0.00010)
    # Wall-clock budget (6h slot = 21600s; leave >=1800s for K=2 scoring!)
    ap.add_argument("--target_train_wall", type=float, default=19800.0)
    ap.add_argument("--post_reserve_s", type=float, default=520.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


def build_member_specs(args, world: int):
    """Build heterogeneous K=2 specs (both D=1024 100% Triton occupancy + 0% 8-GPU Muon pad)."""
    is_default_arch = (args.layers == 24 and args.hidden == 1024 and args.mlp_dim == 3072)
    m0 = {
        "name": "m0_deep24_3x" if is_default_arch else "m0_deep",
        "layers": int(args.layers),
        "hidden": int(args.hidden),
        "mlp_dim": int(args.mlp_dim),
        "heads": int(args.heads),
        "kv_heads": int(args.kv_heads),
        "head_dim": int(args.head_dim),
        "rope_dim": int(args.rope_dim),
        "rope_theta": float(args.rope_theta),
        "gate_groups": int(args.gate_groups),
        "window_schedule": "1024,2048,4096,8192,2048,-1",
        "seed_offset": 0,
        "budget_frac": 1.0 if args.n_members == 1 else 0.54,
        "lr_mult": 0.80,
        "embed_drop_p": 0.025,
        "head_drop_p": 0.025,
        "embed_wd": 0.025,
        "tier_a_frac": 0.89,
        "res0_rel": 0.33,
        "dup_rel": 0.28,
        "repo_alpha": 0.50,
    }
    if args.n_members <= 1:
        return [m0]

    if is_default_arch:
        l1, m1_mlp = 16, 4096
    else:
        l1 = max(2, int(round(args.layers * 2 / 3)))
        if world > 1 and l1 >= world:
            l1 = max(world, (l1 // world) * world)
        m1_mlp = int(args.mlp_dim) * 2

    m1 = {
        "name": "m1_wide16_4x" if is_default_arch else "m1_wide",
        "layers": l1,
        "hidden": int(args.hidden),
        "mlp_dim": m1_mlp,
        "heads": int(args.heads),
        "kv_heads": int(args.kv_heads),
        "head_dim": int(args.head_dim),
        "rope_dim": int(args.rope_dim),
        "rope_theta": float(args.rope_theta) * 0.5,
        "gate_groups": int(args.gate_groups),
        "window_schedule": "1024,2048,4096,-1",
        "seed_offset": 1009,
        "budget_frac": 0.46,
        "lr_mult": 0.88,
        "embed_drop_p": 0.030,
        "head_drop_p": 0.030,
        "embed_wd": 0.030,
        "tier_a_frac": 0.84,
        "res0_rel": 0.38,
        "dup_rel": 0.33,
        "repo_alpha": 0.45,
    }
    return [m0, m1]


class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.n_ctx = int(n_ctx_toks)
        self.eps = float(eps)
        in_dim = self.d * (1 + self.n_ctx)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_cand = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_proj = torch.nn.Linear(self.d, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.55,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.72,
    anneal_min: float = 0.18,
    mom_cooldown: bool = True,
    batch_mult: float = 1.0,
    stage_steps: int = 1,
    crit_batch_exp: float = 0.35,
    sde_ramp_steps: int = 32,
):
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)

    if batch_mult > 1.001 and crit_batch_exp > 0.0:
        ramp = min(1.0, float(max(1, stage_steps)) / float(max(1, sde_ramp_steps)))
        sde_mult = 1.0 + ramp * ((float(batch_mult) ** float(crit_batch_exp)) - 1.0)
        wsd_f = min(1.0, wsd_f * sde_mult)

    lr = peak_lr * min(warm, wsd_f)
    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog
    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return lr, af, mom_cd_frac, cd_prog


@torch.no_grad()
def build_head_fisher_precond(row_nu: torch.Tensor, cum_b2_head: float, prior_alpha: float = 4.0) -> torch.Tensor:
    bc2 = max(1e-6, 1.0 - float(cum_b2_head))
    row_v = row_nu.detach().float() / bc2
    pos = row_v[row_v > 0]
    if pos.numel() >= 16 and prior_alpha > 0.0:
        med_v = max(float(pos.median().item()), 1e-30)
        rel = (row_v / med_v).clamp(min=0.0, max=256.0)
        phi_prior = torch.rsqrt(1.0 + float(prior_alpha) * rel)
    else:
        phi_prior = torch.ones_like(row_v)
    return phi_prior.contiguous()


@torch.no_grad()
def verify_runner_causality(runner, ctok: M.CopyTikTok, seq_len: int, chunk_hint: int = 256, real_ids_1d=None) -> float:
    """Strict prefix-perturbation causality + statelessness check on synthetic + real holdout sequences."""
    c_sz = max(64, int(chunk_hint))
    T_chk = min(int(seq_len), max(c_sz * 3 + 73, 512))
    if T_chk < 32:
        return 0.0
    g = torch.Generator().manual_seed(7171)
    V = int(ctok.vocab_size)
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    tok_resp = ctok.token_to_id("<tool_response>")
    tok_endresp = ctok.token_to_id("</tool_response>")
    tok_call = ctok.token_to_id("<tool_call>")
    tok_endcall = ctok.token_to_id("</tool_call>")
    if tok_resp is not None and tok_endresp is not None and T_chk > 160:
        x[0, 12] = int(tok_resp)
        x[0, 96] = int(tok_endresp)
    if tok_call is not None and tok_endcall is not None and T_chk > 240:
        x[0, 120] = int(tok_call)
        x[0, 130:146] = x[0, 20:36].clone()
        x[0, T_chk - 20] = int(tok_endcall)
    if T_chk > 320:
        x[0, T_chk // 4] = int(ctok.eos_id)
    cut = min(T_chk - 16, max(160, T_chk // 2 + 17))
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = runner.logits(x)[:, :cut]
    ly = runner.logits(y)[:, :cut]
    lx2 = runner.logits(x)[:, :cut]
    worst = max(float((lx - ly).abs().max().item()), float((lx - lx2).abs().max().item()))
    # Also test truncated-prefix cuts (both < chunk and > chunk) matching official nanotb.score causal_check
    cut_short = min(cut - 1, max(32, c_sz // 2 - 7))
    if cut_short >= 16:
        ls = runner.logits(x[:, :cut_short])
        worst = max(worst, float((lx[:, :cut_short] - ls).abs().max().item()))
    lt = runner.logits(x[:, :cut])
    worst = max(worst, float((lx - lt).abs().max().item()))

    if real_ids_1d is not None and len(real_ids_1d) >= 128:
        T_r = min(int(seq_len), 8192, len(real_ids_1d))
        xr = torch.as_tensor(real_ids_1d[:T_r], dtype=torch.long).view(1, T_r)
        cut_r = max(64, (T_r * 2) // 3 + 13)
        if cut_r < T_r - 8:
            yr = xr.clone()
            yr[:, cut_r:] = torch.randint(0, max(2, V - 16), (1, T_r - cut_r), generator=g, dtype=torch.long)
            lrx = runner.logits(xr)[:, :cut_r]
            lry = runner.logits(yr)[:, :cut_r]
            worst = max(worst, float((lrx - lry).abs().max().item()))
    return worst


@torch.no_grad()
def calibrate_dynamic_eval(
    model,
    ctok: M.CopyTikTok,
    head_fisher: torch.Tensor,
    toks,
    cats_mmap,
    offs,
    cal_docs,
    seq_len: int,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool = False,
):
    """16-Arm Chunk-512/256 Analytical Final-SwiGLU + Per-Row Spherical 2TS/3TS DynEval calibration.
    Uses LPT-sharded pre-tagged `cats_mmap` (0 re-tokenization, 0 autograd, 0 trunk recompute).
    """
    t0 = time.perf_counter()
    c_hi = min(512, max(64, seq_len // 4)) if seq_len < 1024 else 512
    c_mid = min(256, max(64, seq_len // 4)) if seq_len < 1024 else 256
    c_lo = min(128, max(64, seq_len // 4)) if seq_len < 1024 else 128

    static_cfg = {
        "name": "static",
        "enabled": False,
        "head_mode": "sph_multits",
        "chunk": c_hi,
        "eta_ultra": 0.0,
        "eta_fast": 0.0,
        "eta_slow": 0.0,
        "gamma_conj": 0.0,
        "gamma_neg": 1.0,
        "r0_pow": 1.0,
        "eta_mlp": 0.0,
        "lr_head": 0.0,
    }
    n_docs = len(cal_docs)
    if n_docs == 0:
        return static_cfg, {"status": "no_cal_docs", "cal_s": 0.0}

    candidates = [
        static_cfg,
        # Clean 2TS head (sr-42/sr-08/sr-64 verified clean winner) at chunk 512/256 (low & mid LRs for strong trunks)
        {"name": f"2ts_{c_hi}_low", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.0, "eta_fast": 0.22, "eta_slow": 0.08, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        {"name": f"2ts_{c_hi}_clean", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        {"name": f"2ts_{c_mid}_clean", "enabled": True, "head_mode": "sph_multits", "chunk": c_mid, "eta_ultra": 0.0, "eta_fast": 0.30, "eta_slow": 0.11, "dec_fast": 0.11, "dec_slow": 0.008, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        # Clean 3TS head (gamma_conj=0.0; sr-38 #9574b2d & sr-42 #fa557ca strong-trunk winner)
        {"name": f"3ts_{c_hi}_clean_low", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.16, "eta_fast": 0.26, "eta_slow": 0.10, "dec_ultra": 0.48, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        # 3TS + bijective conjugate at chunk 512/256
        {"name": f"3ts_{c_hi}_conj", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.22, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.50, "dec_fast": 0.15, "dec_slow": 0.012, "max_rel_tan": 0.30, "gamma_conj": 0.12, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        {"name": f"3ts_{c_mid}_conj", "enabled": True, "head_mode": "sph_multits", "chunk": c_mid, "eta_ultra": 0.24, "eta_fast": 0.32, "eta_slow": 0.13, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0},
        # Joint Final-SwiGLU + Clean 2TS/3TS head (xlow/soft/mid/strong LRs for sub-0.115 trunks)
        {"name": f"2ts_{c_hi}_mlp_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.0, "eta_fast": 0.24, "eta_slow": 0.09, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0025, "dec_mlp": 0.04, "mlp_mode": "full"},
        {"name": f"3ts_{c_hi}_clean_mlp_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.16, "eta_fast": 0.26, "eta_slow": 0.10, "dec_ultra": 0.48, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.003, "dec_mlp": 0.04, "mlp_mode": "full"},
        {"name": f"2ts_{c_hi}_mlp_soft", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.005, "dec_mlp": 0.04, "mlp_mode": "full"},
        {"name": f"2ts_{c_hi}_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.010, "dec_mlp": 0.05, "mlp_mode": "full"},
        {"name": f"2ts_{c_hi}_mlp_strong", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.0, "eta_fast": 0.36, "eta_slow": 0.14, "dec_fast": 0.14, "dec_slow": 0.012, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.016, "dec_mlp": 0.06, "mlp_mode": "full"},
        {"name": f"2ts_{c_mid}_mlp_xlow", "enabled": True, "head_mode": "sph_multits", "chunk": c_mid, "eta_ultra": 0.0, "eta_fast": 0.20, "eta_slow": 0.07, "dec_fast": 0.11, "dec_slow": 0.008, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.0025, "dec_mlp": 0.04, "mlp_mode": "full"},
        {"name": f"2ts_{c_mid}_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": c_mid, "eta_ultra": 0.0, "eta_fast": 0.30, "eta_slow": 0.11, "dec_fast": 0.11, "dec_slow": 0.008, "max_rel_tan": 0.28, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.006, "dec_mlp": 0.04, "mlp_mode": "full"},
        # Joint Final-SwiGLU + 3TS+conj head
        {"name": f"3ts_{c_hi}_conj_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.22, "eta_fast": 0.34, "eta_slow": 0.14, "dec_ultra": 0.50, "dec_fast": 0.15, "dec_slow": 0.012, "max_rel_tan": 0.30, "gamma_conj": 0.12, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.008, "dec_mlp": 0.05, "mlp_mode": "full"},
        {"name": f"3ts_{c_mid}_conj_mlp_mid", "enabled": True, "head_mode": "sph_multits", "chunk": c_mid, "eta_ultra": 0.24, "eta_fast": 0.32, "eta_slow": 0.13, "dec_ultra": 0.42, "dec_fast": 0.12, "dec_slow": 0.010, "max_rel_tan": 0.30, "gamma_conj": 0.14, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.008, "dec_mlp": 0.04, "mlp_mode": "full"},
        # Standalone Final-SwiGLU TTT
        {"name": f"mlp_only_{c_hi}", "enabled": True, "head_mode": "sph_multits", "chunk": c_hi, "eta_ultra": 0.0, "eta_fast": 0.0, "eta_slow": 0.0, "gamma_conj": 0.0, "gamma_neg": 1.0, "r0_pow": 1.0, "eta_mlp": 0.008, "dec_mlp": 0.05, "mlp_mode": "full"},
    ]
    if smoke_mode:
        candidates = [candidates[0], candidates[4], candidates[8], candidates[13]]

    n_cand = len(candidates)
    w_helper = M._M(model, ctok, device, seq_len, dyn_cfg=static_cfg, head_fisher=head_fisher)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(seq_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id_h = int(w_helper.eot_id)
    ln2 = math.log(2.0)
    Wh0 = model.lm_head.weight.detach().float()
    has_last_mlp = model.layers[-1].mlp_dim > 0

    doc_to_idx = {int(d): i for i, d in enumerate(cal_docs)}
    my_docs = EC.shard_docs_balanced(cal_docs, offs, rank, world, max_len=seq_len)

    doc_bits = torch.zeros((n_cand, n_docs), dtype=torch.float64, device=device)
    doc_bytes = torch.zeros((n_docs,), dtype=torch.float64, device=device)

    cached_windows = []
    S = max(1, seq_len // 2)
    for doc in my_docs:
        d_idx = doc_to_idx[int(doc)]
        d_lo, d_hi = int(offs[doc, 0]), int(offs[doc, 1])
        n_tok = d_hi - d_lo
        if n_tok <= c_lo:
            continue
        if smoke_mode and n_tok > seq_len:
            d_lo = d_hi - seq_len
            n_tok = seq_len
        lo, prev = 0, 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            ids_np = np.array(toks[d_lo + lo : d_lo + hi], dtype=np.int64)
            tags_np = np.array(cats_mmap[d_lo + lo : d_lo + hi], dtype=np.uint8)
            arg_mask_np = (tags_np == 6) | (tags_np == 7)
            if len(ids_np) > sf and bool(arg_mask_np[sf:].any()):
                arg_bytes = float(ctok.pb_lens[ids_np[sf:][arg_mask_np[sf:]]].sum())
                if arg_bytes > 0.0:
                    doc_bytes[d_idx] += arg_bytes
                    ids_2d = torch.from_numpy(ids_np)[None].to(device=device, dtype=torch.long)
                    cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_2d, eos_id=eos_id)
                    cos_r = rope_cos.index_select(0, pos_r)
                    sin_r = rope_sin.index_select(0, pos_r)
                    ids_1d = ids_2d.reshape(-1)
                    lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
                    sl_r = (~dk_r) | (ids_1d == eot_id_h) if eot_id_h >= 0 else (~dk_r)
                    if has_last_mlp:
                        x_mid, h_mlp = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(ids_np)),
                            log_pos=lp_r, sink_local=sl_r, return_pre_last_mlp=True,
                        )
                        h_static = model.finish_last_mlp(x_mid, h_mlp)
                    else:
                        x_mid, h_mlp = None, None
                        h_static = model.hidden(
                            ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(ids_np)),
                            log_pos=lp_r, sink_local=sl_r,
                        )
                    w_np, reset_np = M.compute_causal_role_and_reset(ids_np.tolist(), w_helper._role_tbl)
                    w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                    sel_mask = torch.from_numpy(arg_mask_np[sf:]).to(device=device, dtype=torch.bool)
                    cached_windows.append((d_idx, sf, ids_1d, sel_mask, h_static, x_mid, h_mlp, w_tgt, w_np, reset_np))
            if hi == n_tok:
                break
            prev = hi
            lo += S

    for c_idx, c_cfg in enumerate(candidates):
        use_c_mlp = float(c_cfg.get("eta_mlp", 0.0)) > 0.0 and has_last_mlp
        for (d_idx, sf, ids_1d, sel_mask, h_static, x_mid, h_mlp, w_tgt, w_np, reset_np) in cached_windows:
            if use_c_mlp and x_mid is not None:
                logits = M.dyn_logits_from_pre_mlp(
                    model, x_mid, h_mlp, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                    bij_lut=w_helper._bij_lut, return_h=False,
                )
            else:
                logits = M.dyn_logits_from_h_static(
                    Wh0, h_static, ids_1d, w_tgt, w_np, reset_np, head_fisher, c_cfg,
                    bij_lut=w_helper._bij_lut,
                )
            T_w = ids_1d.shape[0]
            nll_bits = F.cross_entropy(logits[sf - 1 : T_w - 1], ids_1d[sf:T_w], reduction="none") / ln2
            doc_bits[c_idx, d_idx] += float(nll_bits[sel_mask].double().sum().item())

    del cached_windows
    if use_ddp:
        dist.all_reduce(doc_bits, op=dist.ReduceOp.SUM)
        dist.all_reduce(doc_bytes, op=dist.ReduceOp.SUM)

    valid_d = doc_bytes > 0
    n_valid = int(valid_d.sum().item())
    total_bytes = float(doc_bytes[valid_d].sum().item())
    if n_valid == 0 or total_bytes <= 0:
        return static_cfg, {"status": "zero_arg_bytes", "cal_s": round(time.perf_counter() - t0, 2)}

    cand_bpb = (doc_bits[:, valid_d].sum(dim=1) / total_bytes).cpu().tolist()
    valid_bytes_np = doc_bytes[valid_d].cpu().numpy()
    per_doc_bpb = (doc_bits[:, valid_d] / doc_bytes[valid_d].unsqueeze(0)).cpu().numpy()
    base_bpb = cand_bpb[0]

    best_idx = 0
    best_gain = 0.0
    best_win_rate = 0.0
    best_doc_wins = 0.0
    for c_idx in range(1, n_cand):
        gain = base_bpb - cand_bpb[c_idx]
        won_mask = per_doc_bpb[c_idx] < (per_doc_bpb[0] - 1e-6)
        doc_wins = float(np.mean(won_mask))
        # Byte-weighted win rate matches Dev AgenticBPB and prevents <chunk-length short docs (0-diff ties) from vetoing real gains
        byte_wins = float(valid_bytes_np[won_mask].sum() / max(1.0, total_bytes))
        if (gain >= 0.00015 and byte_wins >= 0.55 and gain > best_gain) or (smoke_mode and c_idx == 2 and best_idx == 0):
            best_idx = c_idx
            best_gain = gain
            best_win_rate = byte_wins
            best_doc_wins = doc_wins

    cau_diff = 0.0
    if best_idx > 0:
        chosen = dict(candidates[best_idx])
        shrink = 0.94
        for k_lr in ("eta_ultra", "eta_fast", "eta_slow", "lr_head", "eta_mlp"):
            if k_lr in chosen and float(chosen[k_lr]) > 0.0:
                chosen[k_lr] = round(float(chosen[k_lr]) * shrink, 6)
        if rank == 0:
            real_chk = None
            if len(cal_docs) > 0:
                d0 = int(cal_docs[0])
                lo0, hi0 = int(offs[d0, 0]), int(offs[d0, 1])
                if hi0 - lo0 >= 128:
                    real_chk = np.array(toks[max(lo0, hi0 - min(seq_len, 8192)) : hi0], dtype=np.int64)
            test_runner = M._M(model, ctok, device, seq_len, dyn_cfg=chosen, head_fisher=head_fisher)
            cau_diff = verify_runner_causality(
                test_runner, ctok, seq_len, chunk_hint=int(chosen.get("chunk", 256)), real_ids_1d=real_chk
            )
            del test_runner
        if use_ddp:
            ct = torch.tensor([cau_diff], dtype=torch.float64, device=device)
            dist.broadcast(ct, src=0)
            cau_diff = float(ct.item())
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
            chosen = static_cfg
            status = f"rejected_causality:{cau_diff:.3e}"
        else:
            status = f"enabled:{chosen.get('name', best_idx)}"
    else:
        chosen = static_cfg
        status = "kept_static"

    info = {
        "status": status,
        "n_valid_docs": n_valid,
        "total_arg_bytes": int(round(total_bytes)),
        "base_bpb": round(base_bpb, 6),
        "best_cand_name": str(candidates[best_idx].get("name", best_idx)),
        "best_gain_bpb": round(best_gain, 6),
        "best_byte_win_rate": round(best_win_rate, 3),
        "best_doc_win_rate": round(best_doc_wins, 3),
        "cand_scores": {str(c.get("name", i)): round(cand_bpb[i], 6) for i, c in enumerate(candidates)},
        "causal_max_diff": float(cau_diff),
        "cal_s": round(time.perf_counter() - t0, 2),
    }
    return chosen, info


def train_one_member(
    spec: dict,
    member_idx: int,
    member_budget_s: float,
    args,
    ctok: M.CopyTikTok,
    tok_src_path: str,
    toks,
    cats_mmap,
    offs,
    tagger,
    surface_rows,
    meta,
    prompt_hashes,
    sess_hashes,
    shard_of,
    eff_shards: int,
    holdout_all_set: set,
    ptr_oos_docs: list,
    cal_docs: list,
    probe_counts,
    w_tc_shell: float,
    w_reply: float,
    anneal_min: float,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke_mode: bool,
    is_first_member: bool,
):
    """Train, SWA-gate, fold SurfaceEmbedding, calibrate SwiGLU+2TS/3TS DynEval & Wolpert PointerV2, and save 1 member."""
    t_m0 = time.perf_counter()
    m_name = spec["name"]
    m_dir = os.path.join(args.out, m_name)
    m_seed = int(args.seed) + int(spec["seed_offset"])
    torch.manual_seed(m_seed)

    # Member-specific Within-Repo PPS selection plan (all 3 holdout splits strictly excluded!)
    p_inc, repo_ids, sel_stats = DP.compute_selection_plan(
        offs, meta, prompt_hashes, holdout_all_set,
        T=args.seq_len,
        one_win_per_sess=bool(args.one_win_per_sess),
        tier_a_frac=float(spec["tier_a_frac"]),
        repo_alpha=float(spec["repo_alpha"]),
        res0_rel=float(spec["res0_rel"]),
        dup_rel=float(spec["dup_rel"]),
    )
    resampler = DP.GoldenEpochResampler(p_inc, repo_ids, holdout_all_set, seed=m_seed + 777)

    T_final = int(args.seq_len)
    B_final = max(world, (int(args.batch) // world) * world)
    if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
        T1 = max(128, T_final // 2)
        B1 = B_final * 2
        stages = [(T1, B1, float(args.stage1_end)), (T_final, B_final, 2.0)]
    else:
        stages = [(T_final, B_final, 2.0)]
    max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)

    win_sched = [int(x.strip()) for x in spec["window_schedule"].split(",") if x.strip()]
    holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
    layer_windows = []
    for l_i in range(spec["layers"]):
        w_raw = int(win_sched[l_i % len(win_sched)])
        layer_windows.append(-1 if (w_raw < 0 or l_i == spec["layers"] - 1) else w_raw)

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
    for (T_s, _, _) in stages:
        if (T_s, 0) not in epoch_cache:
            epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

    eot_id_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
    mcfg = dict(
        M.CONFIG,
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        eot_id=eot_id,
        layers=spec["layers"],
        hidden=spec["hidden"],
        mlp_dim=spec["mlp_dim"],
        heads=spec["heads"],
        kv_heads=spec["kv_heads"],
        gate_groups=spec["gate_groups"],
        head_dim=spec["head_dim"],
        rope_dim=spec["rope_dim"],
        seq_len=T_final,
        short_window=args.short_window,
        window_pattern=args.window_pattern,
        window_schedule=win_sched,
        rope_theta=float(spec["rope_theta"]),
        unet_skips=bool(args.unet_skips),
        global_shift_nope=bool(args.global_shift_nope),
        diag_beta_low=args.diag_beta_low,
        diag_beta_high=args.diag_beta_high,
        use_ctw_isocopy=bool(args.use_ctw_isocopy),
        use_holo=bool(args.use_holo),
        use_lexmix_v=bool(args.use_lexmix_v),
        use_ssmax=bool(args.use_ssmax),
        use_ptr_sink=bool(args.use_ptr_sink),
        use_recency=bool(args.use_recency),
        use_lexsym_init=bool(args.use_lexsym_init),
        s_iso_init=float(args.s_iso_init),
        ctw0_diag_init=float(args.ctw0_diag_init),
        ctw0_bias_init=float(args.ctw0_bias_init),
        holo_gammas=holo_gammas,
        atom_init=float(args.atom_init),
    )

    model = M.MHGAU(mcfg).to(device)
    model.reset_parameters(m_seed)
    if surface_rows is not None and bool(args.use_surface_embed):
        model.set_surface_rows(surface_rows)

    if not args.smem_ce and device.type == "cuda":
        CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
    smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, spec["hidden"], device) if args.smem_ce else False

    if args.compile and device.type == "cuda":
        OZ.compile_optim_helpers()

    opt = OZ.ShardedSplitMuonH(
        model, rank=rank, world=world,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=200,
        embed_wd=float(spec["embed_wd"]),
    )
    if args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()
    rope_cos, rope_sin = M.rope_tables(T_final, spec["rope_dim"], float(spec["rope_theta"]), device)

    use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
    mtp_cap = min(int(args.mtp_cap), max_local_toks)
    if use_mtp:
        mtp_mod = ToolCallMTPAdapter(spec["hidden"], eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(m_seed)
        mtp_params = list(mtp_mod.parameters())
        mtp_flat_numel = sum(p.numel() for p in mtp_params)
        mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
        mtp_flat_views = []
        off_m = 0
        for p in mtp_params:
            nm = p.numel()
            fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
            mtp_flat_views.append(fv)
            p.grad = fv
            off_m += nm

        def _make_mtp_opt():
            return torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=torch.cuda.is_available(),
            )

        mtp_opt = _make_mtp_opt()
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap, vocab=ctok.vocab_size, hidden=spec["hidden"], device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    else:
        mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
        mtp_params = []

    # 10-category LUTs (cat 9 = rotated-prefix orphan copy in [sf, 4096), damped to 0.42)
    w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.42], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.42], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)

    ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=spec["hidden"], device=device, world=world
    )
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]

    base_scale = (512.0 / spec["hidden"]) ** 0.5 * float(spec["lr_mult"])
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    head_works = []
    anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
    anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50
    use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

    def compute_aux_schedules(t_frac: float):
        if t_frac <= args.anneal_start:
            af_dead, af_src = 1.0, 1.0
        else:
            a_prog = min(1.0, max(0.0, (t_frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
        p_cal = min(1.0, max(0.0, (t_frac - args.stage2_end) / 0.20))
        w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
        w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
        if t_frac >= args.stage2_end:
            stg12_scale = 0.0
        elif t_frac <= args.stage1_end:
            stg12_scale = 1.0
        else:
            stg12_scale = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)
        beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
        lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
        lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0
        return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur

    def run_step(
        batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
        t_frac_cur: float = 0.0, batch_mult: float = 1.0, head_drop_p: float = 0.0,
    ):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur)

        w_lut_cur = (
            af_dead * w_dead_lut
            + af_cur * w_ctx_lut
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
        )
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf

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
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None

        cos = rope_cos.index_select(0, pos_ids)
        sin = rope_sin.index_select(0, pos_ids)
        log_pos = torch.log1p(pos_ids.to(torch.float32) * (1.0 / 16.0))
        sink_local = (~doc_keep) | (ids == eot_id) if eot_id >= 0 else (~doc_keep)
        opt.zero_grads()
        if mtp_flat_buf is not None:
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
        head_works.clear()

        if use_direct_leaf:
            h = model.hidden(
                ids, cos, sin, doc_keep, cu, mx,
                log_pos=log_pos, sink_local=sink_local,
                bf16_layer_views=opt.bf16_layer_views,
                w_ve_all_leaf=opt.w_ve_all_leaf,
            )
        else:
            h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)
        if head_drop_p > 0.0 and model.training:
            h = F.dropout(h, p=head_drop_p, training=True)

        loss_main = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
            conj_tgt, beta_conj_cur, True,
        )

        total_loss = loss_main
        if mtp_active:
            W_det = opt.head_act.detach()
            # CRITICAL FIX: use `model.embed_tokens(...)` so MTP sees composed SurfaceEmbedding vectors!
            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                m2 = idx2.numel()
                h2_in = h.index_select(0, idx2)
                with torch.no_grad():
                    e1_2 = model.embed_tokens(tgt.index_select(0, idx2)).detach()
                z2 = mtp_mod.head2(h2_in, e1_2)
                tgt2 = tgt.index_select(0, idx2 + 1)
                loss2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None,
                    None, 0.0, False,
                )
                total_loss = total_loss + lam2_cur * loss2
            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                m3 = idx3.numel()
                h3_in = h.index_select(0, idx3)
                with torch.no_grad():
                    e1_3 = model.embed_tokens(tgt.index_select(0, idx3)).detach()
                    e2_3 = model.embed_tokens(tgt.index_select(0, idx3 + 1)).detach()
                z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                tgt3 = tgt.index_select(0, idx3 + 2)
                loss3 = CK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                    w_stats[2], None, 8.0, mtp_ws, None, None, None,
                    None, 0.0, False,
                )
                total_loss = total_loss + lam3_cur * loss3

        total_loss.backward()

        mtp_work = None
        if mtp_active and use_ddp and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        if not use_direct_leaf:
            for l_idx, blk in enumerate(model.layers):
                w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                w_uvqk_leaf.grad = torch.cat(
                    [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                )
                wo_leaf.grad = blk.w_o.weight.grad
                if blk.mlp_dim > 0 and w_gu_leaf is not None:
                    w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                    w_down_leaf.grad = blk.w_down.weight.grad
            if opt.w_ve_all_leaf is not None:
                opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
            for p in opt.muon_params:
                p.grad = None

        st = opt.step(
            lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult,
        )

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

        if not use_direct_leaf:
            opt.sync_fp32_to_model()
        return loss_main, st

    # Fast kernel/allocator warmup with exact state restore before clocked training
    model.train()
    model.drop_p = 0.0
    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
    for s_i, (T_s, B_s, _) in enumerate(stages):
        if device.type != "cuda" and s_i > 0:
            break
        n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
        warm_loader = DP.StageLoader(
            toks, cats_mmap, T_s, B_s, rank, world, m_seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        )
        for _ in range(n_warm):
            run_step(warm_loader.next(device), 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.05)
        warm_loader.stop()

    model.load_state_dict(init_sd)
    del init_sd
    if use_mtp and init_mtp_sd is not None:
        mtp_mod.load_state_dict(init_mtp_sd)
        del init_mtp_sd
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
    opt.reset_from_model()
    opt.zero_grads()

    cur_stage_idx = 0
    cur_T, cur_B, cur_end_frac = stages[0]
    base_bt = float(max(1, cur_T * cur_B))
    cur_batch_mult = 1.0
    loader = DP.StageLoader(
        toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        start_ep=0, start_frac=0.0,
    )
    first_batch = loader.next(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    if use_ddp:
        dist.barrier()
    if is_first_member:
        clock.init(args.out)

    n_params = sum(p.numel() for p in model.parameters())
    if rank == 0:
        print(
            f"[member {member_idx}: {m_name}] params={n_params/1e6:.2f}M L={spec['layers']} D={spec['hidden']} "
            f"M={spec['mlp_dim']} budget={member_budget_s:.1f}s drop=(emb={spec['embed_drop_p']},head={spec['head_drop_p']})->0 "
            f"embed_wd={spec['embed_wd']} surf={model.surface_rows is not None} smem_ce={smem_ok} "
            f"stages={stages} sel={sel_stats}",
            flush=True,
        )

    clk_base_s = float(clock.total()) if rank == 0 else 0.0
    if use_ddp:
        cb_t = torch.tensor([clk_base_s], dtype=torch.float64, device=device)
        dist.broadcast(cb_t, src=0)
        clk_base_s = float(cb_t.item())

    step = 0
    stage_steps = 0
    stage_start_s = 0.0
    total_tokens = 0
    stage_log = []
    ctrl_t = torch.zeros(1, dtype=torch.float64, device=device)
    elapsed_m = 0.0
    avg_dt = 0.08
    last_sync_step = 0
    last_sync_m = 0.0
    drop_init = float(spec["embed_drop_p"])
    head_drop_init = float(spec["head_drop_p"])

    try:
        while True:
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T
            batch_cur = first_batch if step == 1 else loader.next(device)
            if step == 1:
                first_batch = None

            clock.start()
            if args.max_steps > 0:
                t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
            else:
                est_m = last_sync_m + (step - 1 - last_sync_step) * avg_dt
                t_frac_sched = min(1.0, est_m / max(1.0, member_budget_s))

            lr_cur, af_cur, mom_cd_cur, cd_prog = clock_wsd_schedule(
                step=step,
                t_frac=t_frac_sched,
                peak_lr=peak_lr,
                warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start,
                anneal_min=anneal_min,
                mom_cooldown=bool(args.mom_cooldown),
                batch_mult=cur_batch_mult,
                stage_steps=stage_steps,
                crit_batch_exp=args.crit_batch_exp,
                sde_ramp_steps=args.sde_ramp_steps,
            )
            # Anneal embed & head dropout linearly to 0 across WSD cooldown so final/SWA weights see 0 dropout
            drop_scale = max(0.0, 1.0 - cd_prog)
            model.drop_p = drop_init * drop_scale
            head_drop_cur = head_drop_init * drop_scale
            ratio = lr_cur / max(1e-12, peak_lr)
            adam_lr_cur = peak_adam_lr * ratio

            loss, st = run_step(
                batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult, head_drop_p=head_drop_cur,
            )

            # Cooldown SWA (`t_frac >= swa_start`, default 0.84..1.00 matching LR 0.30->0.015 band)
            if bool(args.use_swa) and t_frac_sched >= float(args.swa_start):
                swa_int = 1 if smoke_mode else max(1, int(args.swa_every))
                if (opt.swa_n == 0) or (step % swa_int == 0):
                    opt.update_swa()

            go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and elapsed_m >= max(0.0, member_budget_s - 24.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = max(0.0, float(clock.total()) - clk_base_s)
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_m = float(ctrl_t.item())
                if step > last_sync_step:
                    avg_dt = max(1e-4, (new_m - last_sync_m) / float(step - last_sync_step))
                last_sync_m = new_m
                last_sync_step = step
                elapsed_m = new_m
            else:
                elapsed_m = last_sync_m + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % args.log_every == 0 or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                stg_dt = max(1e-6, elapsed_m - stage_start_s)
                stg_step_s = stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                print(
                    f"[{m_name}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                    f"t={elapsed_m:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                    f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} "
                    f"lr={lr_cur:.5f} dp={model.drop_p:.3f} af={af_cur:.2f} swa={opt.swa_n} "
                    f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                    flush=True,
                )

            stop_wall = (args.max_steps == 0 and elapsed_m >= member_budget_s)
            if (not go) or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
                stg_dt = max(1e-6, elapsed_m - stage_start_s)
                stage_log.append({
                    "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps,
                    "end_s": round(elapsed_m, 2), "step_s": round(stg_dt / max(1, stage_steps), 5),
                    "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                })
                break

            t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_m / max(1.0, member_budget_s))
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = max(0.0, float(clock.total()) - clk_base_s)
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_m = float(ctrl_t.item())
                    last_sync_m = elapsed_m
                    last_sync_step = step
                    t_frac_next = elapsed_m / max(1.0, member_budget_s)
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(stage_steps)
                    stg_dt = max(1e-6, elapsed_m - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps,
                        "end_s": round(elapsed_m, 2), "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        "handoff": (int(ep_next), round(float(frac_next), 4)),
                    })
                    loader.stop()
                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    stage_steps = 0
                    stage_start_s = elapsed_m
                    loader = DP.StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                        start_ep=ep_next, start_frac=frac_next,
                    )
                    if rank == 0:
                        print(f"[{m_name} stage->{cur_stage_idx+1}] t={elapsed_m:.1f}s T={cur_T} B={cur_B}", flush=True)
    finally:
        if loader is not None:
            loader.stop()
            loader = None

    if device.type == "cuda":
        torch.cuda.synchronize()

    del ce_ws
    if mtp_ws is not None:
        del mtp_ws
    if mtp_mod is not None:
        del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_params
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # In-clock post-trunk calibration for this member: SWA Gate -> Fold SurfaceEmbedding -> DynEval -> Wolpert PointerV2
    in_post_clk = False
    if not clock.init().done:
        clock.start()
        in_post_clk = True

    model.eval()
    model.drop_p = 0.0
    row_nu_final = opt.sync_fp32_to_model()
    head_fisher = build_head_fisher_precond(row_nu_final, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha)

    # A. Decoupled Trunk/Readout Spherical Cooldown SWA Gate on unseen `cal_docs` (surface_rows STILL attached!)
    if bool(args.use_swa) and opt.swa_n > 0:
        opt.update_swa()
    swa_info = {"enabled": bool(args.use_swa), "swa_n": int(opt.swa_n), "chosen": "final"}
    if bool(args.use_swa) and opt.swa_n >= 2 and len(cal_docs) > 0:
        bpb_final, _ = EC.eval_trunk_holdout_bpb(model, ctok, toks, cats_mmap, offs, cal_docs, rank, world)
        swa_arms = [
            ("swa_all", 1.0, 1.0),
            ("half_all", 0.5, 0.5),
            ("swa_trunk_only", 1.0, 0.0),
            ("half_trunk_only", 0.5, 0.0),
        ]
        arm_scores = {"final": round(bpb_final, 6)}
        best_name, best_bpb, best_pair = "final", bpb_final, (0.0, 0.0)
        for aname, a_tr, a_hd in swa_arms:
            opt.sync_swa_to_model(alpha_trunk=a_tr, alpha_head=a_hd)
            bpb_a, _ = EC.eval_trunk_holdout_bpb(model, ctok, toks, cats_mmap, offs, cal_docs, rank, world)
            arm_scores[aname] = round(bpb_a, 6)
            if math.isfinite(bpb_a) and bpb_a < best_bpb:
                best_name, best_bpb, best_pair = aname, bpb_a, (a_tr, a_hd)
        if best_name == "final":
            opt.restore_final_to_model()
        else:
            opt.sync_swa_to_model(alpha_trunk=best_pair[0], alpha_head=best_pair[1])
        swa_info.update({
            "chosen": best_name,
            "bpb_final": round(bpb_final, 6),
            "bpb_best": round(best_bpb, 6),
            "gain_bpb": round(bpb_final - best_bpb, 6),
            "arms": arm_scores,
        })
        if rank == 0:
            print(f"[{m_name} swa-gate] {swa_info}", flush=True)
    opt.clear_swa()
    del opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # B. Bit-exact fold of SurfaceEmbedding into `model.embed.weight` (0 inference FLOPs!)
    surf_folded = model.fold_surface_rows()
    if rank == 0:
        print(f"[{m_name} surface-fold] folded={surf_folded}", flush=True)

    # C. 14-Arm Chunk-512/256 SwiGLU + Per-Row Spherical 2TS/3TS DynEval calibration on `cal_docs`
    dyn_cfg = {"enabled": False, "lr_head": 0.0}
    dyn_info = {"status": "disabled"}
    if bool(args.dyn_eval) and len(cal_docs) > 0:
        dyn_cfg, dyn_info = calibrate_dynamic_eval(
            model, ctok, head_fisher, toks, cats_mmap, offs, cal_docs,
            seq_len=T_final, device=device, rank=rank, world=world, use_ddp=use_ddp, smoke_mode=smoke_mode,
        )
        if rank == 0:
            print(f"[{m_name} dyn-cal] {dyn_info}", flush=True)

    # D. Wolpert 2-Stage OOS SessionPointerV2 (Stage 1: train docs + early stop; Stage 2: post-DynEval ptr_oos_docs; Gate: post-DynEval cal_docs)
    ptr_mod = None
    ptr_info = {"enabled": False, "status": "disabled"}
    if bool(args.fit_pointer):
        os.makedirs(m_dir, exist_ok=True)
        ptr_mod, ptr_info = P2.fit_pointer_v2(
            model, ctok, toks, cats_mmap, offs, tagger,
            rank=rank, world=world, seed=m_seed,
            cal_docs=cal_docs,
            out=m_dir,
            exclude_all=holdout_all_set,
            ptr_unseen_docs=ptr_oos_docs,
            dyn_cfg=dyn_cfg,
            head_fisher=head_fisher,
            n_train_docs=int(args.pointer_train_docs),
            smoke_mode=smoke_mode,
        )

    if in_post_clk:
        clock.stop()

    # Save member artifacts cleanly to `<out>/<m_name>/`
    ptr_enabled = bool(ptr_info.get("enabled", False)) and (ptr_mod is not None)
    summary = {
        "name": m_name,
        "params_m": round(n_params / 1e6, 2),
        "steps": step,
        "total_tokens": int(total_tokens),
        "clock_s": round(elapsed_m, 2),
        "wall_s": round(time.perf_counter() - t_m0, 2),
        "tokens_per_s": int(round(total_tokens / max(1e-6, elapsed_m))),
        "stages": stage_log,
        "selection": sel_stats,
        "swa_info": swa_info,
        "surface_folded": bool(surf_folded),
        "dyn_calibration": dyn_info,
        "pointer_v2_info": ptr_info,
    }
    if rank == 0:
        os.makedirs(m_dir, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(m_dir, "model.pt"))
        torch.save(head_fisher.cpu(), os.path.join(m_dir, "head_fisher.pt"))
        if not ptr_enabled:
            pp = os.path.join(m_dir, "pointer_v2.pt")
            if os.path.isfile(pp):
                os.remove(pp)
        cfg_out = {
            "model": mcfg,
            "tokenizer_path": tok_src_path,
            "dyn_eval": dyn_cfg,
            "pointer_v2_enabled": ptr_enabled,
            "train_summary": summary,
        }
        with open(os.path.join(m_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(cfg_out, f, indent=2)

    if use_ddp:
        dist.barrier()

    # Thorough memory & Dynamo cleanup before next member
    del model, head_fisher, ptr_mod, rope_cos, rope_sin, epoch_cache
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        try:
            torch._dynamo.reset()
        except Exception:
            pass
    return m_name, summary


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    use_ddp = "RANK" in os.environ
    if use_ddp:
        if torch.cuda.is_available():
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=1800))
        else:
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=1800))
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    _run_ok = False
    try:
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch._dynamo.config.cache_size_limit = 64
                if hasattr(torch._dynamo.config, "recompile_limit"):
                    torch._dynamo.config.recompile_limit = 64
            except Exception:
                pass

        smoke_mode = 0 < args.max_steps <= 16
        train_dir = os.path.join(args.data, "train")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = DP.load_source_tokens(train_dir)
        src_dec = DP.SourceDecoder(tok_src_path)

        # 1. Start async metadata scan overlapped with tokenizer fit & parallel retok
        meta_scanner = DP.AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s) if rank == 0 else None

        pre_hold_src = set()
        if len(src_offs) >= 128:
            rng_h = np.random.default_rng((args.seed, 9911))
            cand_pool = rng_h.choice(len(src_offs), size=min(max(96, int(args.holdout_docs_total)), len(src_offs) // 8), replace=False)
            pre_hold_src = set(int(x) for x in cand_pool)

        # 2. Fit shared IsoHomoCopyTikTok BPE (`V=32,768`) strictly on `--data/train`
        t_tok0 = time.perf_counter()
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok = DP.fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.target_vocab,
                fit_docs=args.tok_fit_docs,
                seed=args.seed,
                exclude_src_set=pre_hold_src,
                slice_toks=args.tok_fit_slice_toks,
                max_mb=args.tok_fit_max_mb,
                tc_frac=args.tok_fit_tc_frac,
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
        if use_ddp:
            dist.barrier()
        if rank != 0:
            ctok = M.CopyTikTok.load(os.path.join(args.out, "custom_tok.json"))
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Parallel retok + 9-category pretag + shared SurfaceEmbedding rows
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = DP.retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = DP.ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = DP.pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = DP.probe_corpus_adaptation(cats_mmap, offs, args)

        surface_rows = (
            LEX.build_surface_rows(ctok.pb, tagger.canon_lut, specials=ctok.special_tokens.values())
            if bool(args.use_surface_embed)
            else None
        )

        # 4. Join metadata scan + build strictly disjoint 3-way unseen-repo split (`ptr_oos / cal / ens`)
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
            if smoke_mode:
                k_tot = min(12, max(6, len(offs) // 10))
            else:
                k_tot = min(int(args.holdout_docs_total), max(24, len(offs) // 10))
            all_holdout = DP.pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_tot, args.seed, args.seq_len)
            rng_sp = np.random.default_rng((args.seed, 55555))
            perm_h = [int(all_holdout[i]) for i in rng_sp.permutation(len(all_holdout))]
            nh = len(perm_h)
            if nh >= 6:
                n_ens = max(2, min(32, nh // 4)) if not smoke_mode else max(2, nh // 3)
                n_cal = max(2, min(32, nh // 4)) if not smoke_mode else max(2, nh // 3)
                n_ptr = max(2, nh - n_ens - n_cal)
                ptr_oos_docs = sorted(perm_h[:n_ptr])
                cal_docs = sorted(perm_h[n_ptr : n_ptr + n_cal])
                ens_docs = sorted(perm_h[n_ptr + n_cal : n_ptr + n_cal + n_ens])
            else:
                ptr_oos_docs = cal_docs = ens_docs = sorted(perm_h)
            plan_pkg = (
                meta, prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards,
                ptr_oos_docs, cal_docs, ens_docs, meta_s, meta_err,
            )
        else:
            plan_pkg = None

        if use_ddp:
            obj = [plan_pkg]
            dist.broadcast_object_list(obj, src=0)
            plan_pkg = obj[0]
        (
            meta, prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards,
            ptr_oos_docs, cal_docs, ens_docs, meta_s, meta_err,
        ) = plan_pkg
        holdout_all_set = set(ptr_oos_docs) | set(cal_docs) | set(ens_docs)

        # 5. Compute total trunk budget across K members with guaranteed scoring margin
        raw_budget_s = float(clock.budget_seconds())
        post_res = 0.0 if args.max_steps > 0 else float(args.post_reserve_s)
        wall_so_far = time.perf_counter() - t_wall0
        tw_t = torch.tensor([wall_so_far], dtype=torch.float64, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_so_far = float(tw_t.item())
        if args.target_train_wall > 0.0:
            total_trunk_budget = min(
                max(60.0, raw_budget_s - post_res),
                max(60.0, float(args.target_train_wall) - wall_so_far - post_res),
            )
        else:
            total_trunk_budget = max(60.0, raw_budget_s - post_res)

        specs = build_member_specs(args, world)
        frac_sum = sum(float(s["budget_frac"]) for s in specs)

        if rank == 0:
            print(
                f"[exp05 setup] wall={wall_so_far:.1f}s tok_fit={t_tok_fit:.1f}s retok={retok_stats['retok_s']:.1f}s "
                f"pretag={pretag_s:.1f}s meta={meta_s:.1f}s(err={meta_err}) V={ctok.vocab_size} "
                f"K={len(specs)} total_trunk_budget={total_trunk_budget:.1f}s "
                f"disjoint_holdout=(ptr_oos={len(ptr_oos_docs)}, cal={len(cal_docs)}, ens={len(ens_docs)})",
                flush=True,
            )

        # 6. Sequential training + post-calibration of all K heterogeneous members
        member_rels = []
        member_summaries = []
        for m_idx, spec in enumerate(specs):
            m_budget = total_trunk_budget * (float(spec["budget_frac"]) / max(1e-6, frac_sum))
            m_rel, m_sum = train_one_member(
                spec=spec,
                member_idx=m_idx,
                member_budget_s=m_budget,
                args=args,
                ctok=ctok,
                tok_src_path=tok_src_path,
                toks=toks,
                cats_mmap=cats_mmap,
                offs=offs,
                tagger=tagger,
                surface_rows=surface_rows,
                meta=meta,
                prompt_hashes=prompt_hashes,
                sess_hashes=sess_hashes,
                shard_of=shard_of,
                eff_shards=eff_shards,
                holdout_all_set=holdout_all_set,
                ptr_oos_docs=ptr_oos_docs,
                cal_docs=cal_docs,
                probe_counts=probe_counts,
                w_tc_shell=w_tc_shell,
                w_reply=w_reply,
                anneal_min=anneal_min,
                device=device,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                smoke_mode=smoke_mode,
                is_first_member=(m_idx == 0),
            )
            member_rels.append(m_rel)
            member_summaries.append(m_sum)

        # 7. Disjoint-holdout Ensemble Mixture Calibration + Ensemble-Level OOS RenderCopy-V2
        in_ens_clk = False
        if not clock.init().done:
            clock.start()
            in_ens_clk = True

        if len(member_rels) == 1:
            # Copy single member files up to root so single-member mode works seamlessly too
            ens_cfg = {
                "members": member_rels,
                "weights": [1.0],
                "inv_temps": [1.0],
                "calibration": {"mode": "single_member"},
            }
            if rank == 0:
                with open(os.path.join(args.out, "ensemble.json"), "w") as f:
                    json.dump(ens_cfg, f, indent=2)
            if use_ddp:
                dist.barrier()
        else:
            ens_cfg = EC.calibrate_ensemble_mixture(
                out_dir=args.out,
                member_rels=member_rels,
                ctok=ctok,
                toks=toks,
                cats=cats_mmap,
                offs=offs,
                ens_docs=ens_docs,
                device=device,
                rank=rank,
                world=world,
                steps=30 if smoke_mode else 80,
                temp_min_gain_bpb=0.00010,
            )

        rc_info = {"enabled": False, "status": "disabled"}
        if bool(args.fit_rendercopy) and len(ptr_oos_docs) > 0 and len(ens_docs) > 0:
            if use_ddp:
                dist.barrier()
            ens_runner = M.load(args.out, device)
            _, rc_info = RC.fit_rendercopy_on_runner(
                runner=ens_runner,
                ctok=ctok,
                toks=toks,
                cats=cats_mmap,
                offs=offs,
                fit_doc_ids=ptr_oos_docs,
                val_doc_ids=ens_docs,
                device=device,
                rank=rank,
                world=world,
                out_dir=args.out,
                min_gain_bpb=float(args.rendercopy_min_gain),
                smoke_mode=smoke_mode,
            )
            del ens_runner
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 8. Final strict causality + statelessness gate on the FULL loaded `_EnsembleM`
        final_cau = 0.0
        if use_ddp:
            dist.barrier()
        if rank == 0:
            real_ens_chk = None
            if len(ens_docs) > 0:
                d0 = int(ens_docs[0])
                lo0, hi0 = int(offs[d0, 0]), int(offs[d0, 1])
                if hi0 - lo0 >= 128:
                    real_ens_chk = np.array(toks[max(lo0, hi0 - min(args.seq_len, 8192)) : hi0], dtype=np.int64)
            full_runner = M.load(args.out, device)
            final_cau = verify_runner_causality(
                full_runner, ctok, args.seq_len, chunk_hint=256, real_ids_1d=real_ens_chk
            )
            if not (math.isfinite(final_cau) and final_cau <= 1e-4):
                print(f"[final-causality] WARN diff={final_cau:.3e}, removing rendercopy.pt...", flush=True)
                rc_p = os.path.join(args.out, "rendercopy.pt")
                if os.path.isfile(rc_p):
                    os.remove(rc_p)
                    rc_info["enabled"] = False
                    rc_info["status"] = f"rejected_causality:{final_cau:.3e}"
                del full_runner
                full_runner = M.load(args.out, device)
                final_cau = verify_runner_causality(
                    full_runner, ctok, args.seq_len, chunk_hint=256, real_ids_1d=real_ens_chk
                )
            del full_runner
            print(f"[final-causality] ensemble_max_diff={final_cau:.3e}", flush=True)

        if in_ens_clk:
            clock.stop()

        if rank == 0:
            tot_clk = float(clock.total())
            tot_wall = time.perf_counter() - t_wall0
            top_summary = {
                "clock_s": round(tot_clk, 2),
                "wall_s": round(tot_wall, 2),
                "n_members": len(member_rels),
                "members": member_summaries,
                "ensemble": ens_cfg,
                "rendercopy_v2": rc_info,
                "final_causal_max_diff": float(final_cau),
                "disjoint_holdout": {
                    "ptr_oos": len(ptr_oos_docs),
                    "cal": len(cal_docs),
                    "ens": len(ens_docs),
                },
            }
            with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(top_summary, f, indent=2)
            print(
                f"[exp05 done] clock={tot_clk:.2f}s wall={tot_wall:.1f}s K={len(member_rels)} "
                f"ens={ens_cfg.get('calibration')} rc={rc_info} cau={final_cau:.3e}",
                flush=True,
            )

        _run_ok = True
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            if _run_ok:
                dist.barrier()
            _cleanup_retok_dir(retok_tmp_dir, rank)
            if _run_ok:
                dist.barrier()
            dist.destroy_process_group()
        else:
            _cleanup_retok_dir(retok_tmp_dir, rank)


if __name__ == "__main__":
    _run_main()
