"""`sr-23/exp05b` — Group B `[B][15m-sub10]` / `[B][60m]` Pure-Static Causal LM Trainer (`SysBodyMacro + ExtraANorm + Power-EMA`).

100% pure static causal LM scoring (`test_time_adaptation=false`).
Supports both full-corpus / `sub10` 8-GPU DDP runs (`--b15m_screen 0`, overlapped zero-leakage metadata + retokenization,
non-blocking `ExtraStreamDaemon`, live sharded `[curve]` evaluation, and rank-synchronous `EDM2 Power-EMA` + Frobenius-Sphere
SWA + folded `1/tau*` output-head calibration) and 8-arm `[B][15m]` parallel screening (`--b15m_screen 1`).
"""
import argparse
import json
import math
import os
import pickle
import shutil
import sys
import time
import traceback
import warnings

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans
import b15m_arms as BA
import cuda_kernels as CK
import data_setup as DS
import lexical_surface as LS
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=1337)

    # Group B `[B][60m]` / `[B][unlimited]` full-corpus 8-GPU DDP trainer (also supports `--b15m_screen 1`)
    ap.add_argument("--b15m_screen", type=int, default=0)
    ap.add_argument("--preflight_all_arms", type=int, default=0)
    ap.add_argument("--preflight_tiny", type=int, default=0)
    ap.add_argument("--single_arm_idx", type=int, default=-1)
    ap.add_argument("--b15m_subset_eff_toks", type=int, default=32_000_000)
    ap.add_argument("--b15m_seen_docs", type=int, default=80)
    ap.add_argument("--b15m_unseen_docs", type=int, default=128)
    ap.add_argument("--b15m_sel_docs", type=int, default=64)
    ap.add_argument("--b15m_stages", type=str, default="8192:4:0.20,16384:2:0.70,32768:1:2.00")
    ap.add_argument("--sub10_proxy", type=int, default=0)
    ap.add_argument("--sub10_milestones_mitok", type=str, default="150,300,450,600,750,900,1050")
    ap.add_argument("--b15m_milestones_mitok", type=str, default="32,48,64,80,96,128,160")
    ap.add_argument("--ddp_milestones_gitok", type=str, default="0.25,0.50,1.00,1.50,2.00,2.50,3.00,3.50,4.00,4.50,5.00")
    ap.add_argument("--b15m_lr_mult", type=float, default=0.65)
    ap.add_argument("--b15m_train_budget_s", type=float, default=505.0)
    ap.add_argument("--b15m_hard_wall_s", type=float, default=612.0)

    # Extra-stream + Res1-Target-Cooldown + ExtraRoleGate (`sr-23/exp06`: `[B][60m]` full `/data/train` + `/data/train/extra/`)
    ap.add_argument("--use_extra_stream", type=int, default=1)
    ap.add_argument("--extra_mix_max", type=float, default=0.42)
    ap.add_argument("--extra_mix_end", type=float, default=0.00)
    ap.add_argument("--extra_chunk_toks", type=int, default=0)
    ap.add_argument("--extra_max_chunks", type=int, default=44)
    ap.add_argument("--extra_prose_gate", type=float, default=0.25)
    ap.add_argument("--extra_ctx_gate", type=float, default=0.50)
    ap.add_argument("--res1_cooldown", type=int, default=1)
    ap.add_argument("--cd_res0_rel", type=float, default=0.0)
    ap.add_argument("--cd_tier_a_frac", type=float, default=0.98)
    ap.add_argument("--cd_extra_tier0_only", type=int, default=1)

    # Trunk defaults: Zero-Pad 352.4M (`16L x 1024, mlp_dim=3072 = 3*D`, 0.0% 8-GPU ZeRO-1 shard padding)
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,8192,1024,2048,4096,-1")
    ap.add_argument("--rope_theta", type=float, default=1000000.0)
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--mlp_dim", type=int, default=3072)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=16)
    ap.add_argument("--gate_groups", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--rope_dim", type=int, default=32)
    ap.add_argument("--unet_skips", type=int, default=1)
    ap.add_argument("--global_shift_nope", type=int, default=1)
    ap.add_argument("--diag_beta_low", type=float, default=0.05)
    ap.add_argument("--diag_beta_high", type=float, default=0.80)
    ap.add_argument("--use_head_arb", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_ssmax", type=int, default=0)
    ap.add_argument("--use_attn_sink", type=int, default=0)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)

    # Schedule & optimizer flags (`wsd_decay=0.30` -> `stable_end = 0.70`, aligned with `stage2_end=0.70` & Res1-Cooldown)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.30)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--muon_mode", type=str, default="normuonh")
    ap.add_argument("--muon_sw_gamma_max", type=float, default=4.5e-4)
    ap.add_argument("--emb_drop", type=float, default=0.03)
    ap.add_argument("--head_drop", type=float, default=0.03)
    ap.add_argument("--emb_wd", type=float, default=0.05)
    ap.add_argument("--swa_k", type=int, default=12)
    ap.add_argument("--swa_start", type=float, default=0.76)
    ap.add_argument("--swa_wide_k", type=int, default=20)
    ap.add_argument("--swa_wide_start", type=float, default=0.62)
    ap.add_argument("--swa_pema_k", type=int, default=48)
    ap.add_argument("--swa_pema_start", type=float, default=0.15)
    ap.add_argument("--swa_pema_gamma", type=float, default=1.94)
    ap.add_argument("--swa_cal_temp", type=int, default=1)
    ap.add_argument("--swa_cal_min_gain", type=float, default=5e-5)

    # Data / tokenizer / anti-memorization levers (`one_win_per_sess=0, ctx_warmup=4096` -> 87.5% supervised tiling + `TM-SARS`)
    ap.add_argument("--setup_workers", type=int, default=64)
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=0)
    ap.add_argument("--force_primary", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.75)
    ap.add_argument("--repo_alpha", type=float, default=0.35)
    ap.add_argument("--res0_rel", type=float, default=0.35)
    ap.add_argument("--dup_rel", type=float, default=0.35)
    ap.add_argument("--meta_timeout_s", type=float, default=300.0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2200)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=42.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=240.0)
    ap.add_argument("--bpe_p_split", type=float, default=0.06)
    ap.add_argument("--bpe_split_off_frac", type=float, default=0.70)
    ap.add_argument("--use_surface_embed", type=int, default=1)
    ap.add_argument("--forge_rare_floor", type=float, default=0.45)
    ap.add_argument("--excess_alpha_max", type=float, default=0.0)
    ap.add_argument("--excess_ramp_start", type=float, default=0.15)
    ap.add_argument("--excess_off_start", type=float, default=0.78)
    ap.add_argument("--use_block_dedup", type=int, default=0)

    # Loss & auxiliary MTP weights (10-category `sr-37` static recipe)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--anneal_min_dead", type=float, default=-1.0)
    ap.add_argument("--anneal_min_src", type=float, default=-1.0)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--z_loss", type=float, default=2e-4)
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)

    # Optional pure-static multi-member ensemble (`--ensemble 2`, static trunk logits only)
    ap.add_argument("--ensemble", type=int, default=1)
    ap.add_argument("--m0_frac", type=float, default=0.50)
    ap.add_argument("--m1_layers", type=int, default=0)
    ap.add_argument("--m1_hidden", type=int, default=0)
    ap.add_argument("--m1_mlp_dim", type=int, default=0)
    ap.add_argument("--m1_heads", type=int, default=0)
    ap.add_argument("--m1_kv_heads", type=int, default=0)
    ap.add_argument("--m1_head_dim", type=int, default=0)
    ap.add_argument("--m1_batch", type=int, default=0)
    ap.add_argument("--m1_window_schedule", type=str, default="")
    ap.add_argument("--m1_seed_offset", type=int, default=1337)
    ap.add_argument("--m1_lr_mult", type=float, default=0.0)
    ap.add_argument("--m1_muon_mode", type=str, default="")

    ap.add_argument("--post_reserve_s", type=float, default=55.0)
    ap.add_argument("--target_train_wall", type=float, default=3465.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=100)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


class _MTPHorizonHead(torch.nn.Module):
    """Training-only Teacher-Forced Gated Bilinear Horizon Head (`k=2` or `k=3`, zero inference cost)."""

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
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.68,
    anneal_min: float = 0.15,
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
    return lr, af, mom_cd_frac


def compute_excess_alpha(t_frac: float, alpha_max: float, ramp_start: float = 0.15, off_start: float = 0.78) -> float:
    """Ramps `0 -> alpha_max` over `[ramp_start, ramp_start + 0.15]`, holds, then anneals `alpha_max -> 0` in `[off_start, 1.0]`."""
    if alpha_max <= 0.0 or t_frac <= ramp_start or t_frac >= 1.0:
        return 0.0
    ramp_end = min(off_start, ramp_start + 0.15)
    if t_frac < ramp_end:
        return float(alpha_max) * ((t_frac - ramp_start) / max(1e-6, ramp_end - ramp_start))
    if t_frac <= off_start:
        return float(alpha_max)
    return float(alpha_max) * max(0.0, 1.0 - (t_frac - off_start) / max(1e-6, 1.0 - off_start))


def parse_b15m_stages(spec_str: str, T_cap: int, smoke_mode: bool):
    if smoke_mode:
        t_sm = min(int(T_cap), 512)
        return [(max(128, t_sm // 2), 2, 0.40), (t_sm, 1, 2.00)]
    out = []
    for part in spec_str.split(","):
        part = part.strip()
        if not part:
            continue
        t_s, b_s, e_s = part.split(":")
        t_v = min(int(T_cap), int(t_s))
        b_v = max(1, int(b_s) * max(1, int(t_s) // max(1, t_v)))
        out.append((t_v, b_v, float(e_s)))
    return out or [(int(T_cap), 1, 2.0)]


def _atomic_write_json(path: str, obj: dict):
    tmp_p = f"{path}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_p, path)


def _accum_swa_snapshot(model, acc_sd: dict | None, norm_acc: dict | None):
    cur_sd = model.state_dict()
    if acc_sd is None:
        acc_sd = {}
        norm_acc = {}
        for k, v in cur_sd.items():
            vf = v.detach().float().cpu().clone()
            acc_sd[k] = vf
            if k.startswith("layers.") and vf.ndim == 2:
                norm_acc[k] = float(vf.norm().item())
    else:
        for k, v in cur_sd.items():
            vf = v.detach().float().cpu()
            acc_sd[k].add_(vf)
            if k in norm_acc:
                norm_acc[k] += float(vf.norm().item())
    return acc_sd, norm_acc


@torch.no_grad()
def _accum_pema_snapshot(
    model: torch.nn.Module,
    pema_sd: dict,
    pema_norms: dict,
    last_t: float,
    cur_t: float,
    gamma: float = 1.94,
):
    """Continuous-time EDM2 Power-EMA accumulator (`Karras et al. 2024`, `beta = (t_prev / t_cur)^(gamma + 1)`)."""
    t_c = max(1e-4, float(cur_t))
    cur_sd = model.state_dict()
    if pema_sd is None:
        pema_sd = {}
        pema_norms = {}
        for k, v in cur_sd.items():
            vf = v.detach().float().cpu().clone()
            pema_sd[k] = vf
            if k.startswith("layers.") and vf.ndim == 2:
                pema_norms[k] = float(vf.norm().item())
        return pema_sd, pema_norms, t_c
    t_p = max(1e-4, min(float(last_t), t_c))
    beta_k = (t_p / t_c) ** (float(gamma) + 1.0)
    w_new = 1.0 - beta_k
    for k, v in cur_sd.items():
        vf = v.detach().float().cpu()
        pema_sd[k].mul_(beta_k).add_(vf, alpha=w_new)
        if k in pema_norms:
            pema_norms[k] = beta_k * pema_norms[k] + w_new * float(vf.norm().item())
    return pema_sd, pema_norms, t_c


def _build_pema_candidate_sd(
    final_sd_cpu: dict,
    pema_sd: dict,
    pema_norms: dict,
    last_t: float,
    gamma: float = 1.94,
    head_mode: str = "chord",
    sphere_alpha: float = 0.0,
) -> dict:
    """Folds final `t=1.0` EDM2 Power-EMA step and optional Frobenius-Hyperball norm retraction."""
    t_p = max(1e-4, min(float(last_t), 1.0))
    beta_fin = (t_p / 1.0) ** (float(gamma) + 1.0)
    w_fin = 1.0 - beta_fin
    sa = float(sphere_alpha)
    out = {}
    for k, v_fin in final_sd_cpu.items():
        v_avg = pema_sd[k] * beta_fin + v_fin * w_fin
        if sa > 0.0 and k in pema_norms:
            r_fin = float(v_fin.norm().item())
            r_bar = beta_fin * pema_norms[k] + w_fin * r_fin
            r_avg = max(1e-12, float(v_avg.norm().item()))
            r_tgt = r_avg + sa * (r_bar - r_avg)
            v_cand = v_avg * (r_tgt / r_avg)
        elif sa > 0.0 and k == "lm_head.weight" and head_mode == "frob":
            r_fin = float(v_fin.norm().item())
            r_avg = max(1e-12, float(v_avg.norm().item()))
            r_tgt = r_avg + sa * (r_fin - r_avg)
            v_cand = v_avg * (r_tgt / r_avg)
        else:
            v_cand = v_avg
        out[k] = v_cand
    return out


def _build_swa_candidate_sd(
    final_sd_cpu: dict,
    acc_sd: dict,
    norm_acc: dict,
    n_snaps: int,
    head_mode: str = "frob",
    blend_final: float = 0.0,
    sphere_alpha: float = 1.0,
) -> dict:
    """Constructs partial/full Frobenius-Hyperball trunk + `{frob, chord}` `lm_head` SWA state dict."""
    n_tot = float(n_snaps + 1)
    bf = float(blend_final)
    sa = float(sphere_alpha)
    out = {}
    for k, v_fin in final_sd_cpu.items():
        v_avg = (acc_sd[k] + v_fin) / n_tot
        if k in norm_acc:
            r_fin = float(v_fin.norm().item())
            r_bar = (norm_acc[k] + r_fin) / n_tot
            r_avg = max(1e-12, float(v_avg.norm().item()))
            r_tgt = r_avg + sa * (r_bar - r_avg)
            v_cand = v_avg * (r_tgt / r_avg)
            if bf > 0.0:
                v_mix = (1.0 - bf) * v_cand + bf * v_fin
                r_mix = (1.0 - bf) * r_tgt + bf * r_fin
                v_cand = v_mix * (r_mix / max(1e-12, float(v_mix.norm().item())))
        elif k == "lm_head.weight" and head_mode == "frob":
            r_fin = float(v_fin.norm().item())
            r_avg = max(1e-12, float(v_avg.norm().item()))
            r_tgt = r_avg + sa * (r_fin - r_avg)
            v_cand = v_avg * (r_tgt / r_avg)
            if bf > 0.0:
                v_mix = (1.0 - bf) * v_cand + bf * v_fin
                v_cand = v_mix * (r_fin / max(1e-12, float(v_mix.norm().item())))
        else:
            v_cand = ((1.0 - bf) * v_avg + bf * v_fin) if bf > 0.0 else v_avg
        out[k] = v_cand
    return out


def _auto_win_sched(raw_ws: str, n_layers: int) -> str:
    ws = str(raw_ws)
    if ws in ("", BA.WIN_SCHED_16L):
        if int(n_layers) == 24:
            return BA.WIN_SCHED_24L
        if int(n_layers) == 12:
            return BA.WIN_SCHED_12L
        return BA.WIN_SCHED_16L if ws == "" else ws
    return ws


def build_arm_spec_from_cli(args) -> dict:
    win_sched = _auto_win_sched(args.window_schedule, int(args.layers))
    return {
        "arm_id": 0,
        "name": "sub10_proxy_ddp" if bool(args.sub10_proxy) else "single_recipe_ddp",
        "seed": int(args.seed),
        "batch": int(args.batch),
        "lr_mult": float(args.lr_mult),
        "layers": int(args.layers),
        "hidden": int(args.hidden),
        "mlp_dim": int(args.mlp_dim),
        "heads": int(args.heads),
        "kv_heads": int(args.kv_heads),
        "head_dim": int(args.head_dim),
        "window_schedule": win_sched,
        "muon_mode": str(args.muon_mode),
        "muon_sw_gamma_max": float(args.muon_sw_gamma_max),
        "emb_drop": float(args.emb_drop),
        "head_drop": float(args.head_drop),
        "emb_wd": float(args.emb_wd),
        "bpe_p_split": float(args.bpe_p_split),
        "bpe_split_off_frac": float(args.bpe_split_off_frac),
        "use_surface_embed": bool(args.use_surface_embed),
        "forge_rare_floor": float(args.forge_rare_floor),
        "excess_alpha_max": float(args.excess_alpha_max),
        "excess_ramp_start": float(args.excess_ramp_start),
        "excess_off_start": float(args.excess_off_start),
        "use_block_dedup": bool(args.use_block_dedup),
        "force_primary": bool(args.force_primary),
        "swa_k": int(args.swa_k),
        "swa_start": float(args.swa_start),
        "w_tool": float(args.w_tool),
        "w_think": float(args.w_think),
        "w_user": float(args.w_user),
        "w_reply": float(args.w_reply),
        "w_copy_src": float(args.w_copy_src),
        "anneal_min": float(args.anneal_min),
        "anneal_min_dead": float(args.anneal_min_dead),
        "anneal_min_src": float(args.anneal_min_src),
        "budget_frac": 1.0,
        "is_last_member": True,
        "out_subdir": "",
    }


def build_ensemble_arm_specs_from_cli(args) -> list:
    sp0 = build_arm_spec_from_cli(args)
    k_ens = max(1, int(args.ensemble))
    if k_ens <= 1:
        return [sp0]
    if k_ens != 2:
        raise ValueError(f"Unsupported --ensemble={k_ens}; expected 1 or 2")

    f0 = min(0.85, max(0.15, float(args.m0_frac)))
    sp0["name"] = "member_0"
    sp0["budget_frac"] = f0
    sp0["is_last_member"] = False
    sp0["out_subdir"] = "member_0"

    sp1 = dict(sp0)
    m1_layers = int(args.m1_layers) if int(args.m1_layers) > 0 else int(args.layers)
    m1_hidden = int(args.m1_hidden) if int(args.m1_hidden) > 0 else int(args.hidden)
    m1_mlp_dim = int(args.m1_mlp_dim) if int(args.m1_mlp_dim) > 0 else int(args.mlp_dim)
    m1_heads = int(args.m1_heads) if int(args.m1_heads) > 0 else int(args.heads)
    m1_kv_heads = int(args.m1_kv_heads) if int(args.m1_kv_heads) > 0 else m1_heads
    m1_head_dim = int(args.m1_head_dim) if int(args.m1_head_dim) > 0 else int(args.head_dim)
    m1_batch = int(args.m1_batch) if int(args.m1_batch) > 0 else int(args.batch)
    m1_ws = str(args.m1_window_schedule) if str(args.m1_window_schedule) else _auto_win_sched(args.window_schedule, m1_layers)
    m1_lr = float(args.m1_lr_mult) if float(args.m1_lr_mult) > 0.0 else float(args.lr_mult)
    m1_muon = str(args.m1_muon_mode) if str(args.m1_muon_mode) else str(args.muon_mode)

    sp1.update({
        "arm_id": 1,
        "name": "member_1",
        "seed": int(args.seed) + int(args.m1_seed_offset),
        "batch": m1_batch,
        "lr_mult": m1_lr,
        "layers": m1_layers,
        "hidden": m1_hidden,
        "mlp_dim": m1_mlp_dim,
        "heads": m1_heads,
        "kv_heads": m1_kv_heads,
        "head_dim": m1_head_dim,
        "window_schedule": m1_ws,
        "muon_mode": m1_muon,
        "budget_frac": 1.0 - f0,
        "is_last_member": True,
        "out_subdir": "member_1",
    })
    return [sp0, sp1]


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    global_rank_env = int(os.environ.get("RANK", "0"))
    local_rank_env = int(os.environ.get("LOCAL_RANK", "0"))
    world_env = int(os.environ.get("WORLD_SIZE", "1"))
    b15m_mode = bool(args.b15m_screen)

    tmp_dir = None
    active_loader_ref = [None]
    live_meta_ref = [None]
    live_extra_ref = [None]
    try:
        # 1. Pre-CUDA rank-0 corpus setup (`os.fork`-safe BEFORE any CUDA context initialization!)
        ctok, tagger, toks, cats_mmap, ref_mmap, dedup_mmap, tmp_dir, plan_obj = DS.run_pre_cuda_corpus_setup(
            args, local_rank_env=local_rank_env, global_rank_env=global_rank_env
        )
        live_meta_ref[0] = plan_obj.get("_live_meta_scanner")
        live_extra_ref[0] = plan_obj.get("_live_extra_ctrl")
        t_setup_done = time.perf_counter() - t_wall0

        # 2. Initialize device (NO cross-rank NCCL communicator in `b15m_screen=1` -> zero NCCL watchdog hazard!)
        has_cuda = torch.cuda.is_available()
        use_ddp = (not b15m_mode) and ("RANK" in os.environ) and (world_env > 1)
        if has_cuda:
            torch.cuda.set_device(local_rank_env)
            device = torch.device("cuda", local_rank_env)
        else:
            device = torch.device("cpu")

        if use_ddp:
            if has_cuda:
                dist.init_process_group("nccl", device_id=device)
            else:
                dist.init_process_group("gloo")
            rank_ddp, world_ddp = dist.get_rank(), dist.get_world_size()
        else:
            rank_ddp, world_ddp = 0, 1

        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        offs = plan_obj["offs"]
        doc_indices = plan_obj.get("doc_indices")
        prompt_hashes = plan_obj.get("prompt_hashes")
        repos_loc_init = plan_obj.get("repos_loc") or ([""] * len(offs))
        insts_loc_init = plan_obj.get("insts_loc") or ([""] * len(offs))
        langs_loc_init = plan_obj.get("langs_loc") or ([""] * len(offs))
        res_flags_ready_init = bool(plan_obj.get("res_flags_ready", False))
        res_flags_path_init = os.path.join(tmp_dir, "train_res_flags.npy")
        if res_flags_ready_init and os.path.isfile(res_flags_path_init):
            res_loc_init = np.load(res_flags_path_init).astype(np.int8)
        else:
            res_loc_init = np.full(len(offs), -1, dtype=np.int8)
            res_flags_ready_init = False
        sess_hashes = plan_obj["sess_hashes"]
        shard_of = plan_obj["shard_of"]
        eff_shards = int(plan_obj["eff_shards"])
        holdout_docs = plan_obj["holdout_docs"]
        holdout_set = set(int(x) for x in holdout_docs)
        p_inc = plan_obj["p_inc"]
        repo_ids = plan_obj["repo_ids"]
        sel_stats = plan_obj["sel_stats"]
        retok_stats = plan_obj["retok_stats"]
        left_lut = plan_obj["left_lut"]
        right_lut = plan_obj["right_lut"]
        rare_lut = plan_obj["rare_lut"]
        eval_groups = plan_obj["eval_groups"]
        tok_src_path = plan_obj["tok_src_path"]

        probe_counts, w_tc_shell_probe, w_reply_probe, anneal_min_probe = DS.probe_corpus_adaptation(
            cats_mmap, offs, args
        )
        smoke_mode = (0 < args.max_steps <= 16 and args.seq_len < 8192) or bool(args.preflight_all_arms)

        T_final = int(args.seq_len)
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        if args.compile and device.type == "cuda":
            try:
                torch._dynamo.config.recompile_limit = 64
            except Exception:
                pass
            OZ.compile_optim_helpers(muon_mode=args.muon_mode)

        # Shared 20-Category LUTs (`0..9` = `/data/train`, `10..19` = `/data/train/extra/` with `ExtraRoleGate`)
        w_synth_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
            ],
            dtype=torch.float32, device=device,
        )
        w_copy_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0,
            ],
            dtype=torch.float32, device=device,
        )
        mtp_cat_lut = torch.tensor(
            [
                0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 1.00,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 1.00, 1.00, 0.0, 1.00,
            ],
            dtype=torch.float32, device=device,
        )
        conj_cat_lut = torch.tensor(
            [
                True, False, True, True, False, False, True, True, True, True,
                True, False, True, True, False, False, True, True, True, True,
            ],
            dtype=torch.bool, device=device,
        )
        ctx_floor_cat_lut = torch.tensor(
            [
                True, True, True, True, False, False, False, False, True, False,
                True, False, True, False, False, False, False, False, True, False,
            ],
            dtype=torch.bool, device=device,
        )
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        rare_lut_gpu = torch.from_numpy(rare_lut).to(device=device, dtype=torch.bool)
        n_conj_pairs = int(np.sum(tagger.phi_arr >= 0))
        has_conj_vocab = (n_conj_pairs > 0) and (args.beta_conj_max > 0.0)
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        # Precompute SurfaceEmbed group mapping once on CPU (excluding special tokens AND `SysBodyMacro` IDs)
        special_ids_surf = set(ctok.special_tokens.values()) | set(getattr(ctok, "macro_ids", ()))
        surf_rows_cpu, surf_sizes, surf_stats = LS.build_transducer_surface_groups(
            ctok.pb, tagger.canon_lut, special_ids=special_ids_surf
        )

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        ensemble_ddp_mode = (not b15m_mode) and (int(args.ensemble) >= 2)

        if b15m_mode:
            stages_common = parse_b15m_stages(args.b15m_stages, T_final, smoke_mode)
            if smoke_mode:
                milestone_tokens = [max(256, stages_common[0][0] * stages_common[0][1] * 2)]
            else:
                milestone_tokens = [
                    int(round(float(x.strip()) * 1024 * 1024))
                    for x in args.b15m_milestones_mitok.split(",")
                    if x.strip()
                ]
            eff_wall_budget_s = float(args.b15m_hard_wall_s)
            reserve_s = 52.0
            wall_loop_deadline_s = float(args.b15m_hard_wall_s)
            shared_train_budget_s = min(
                float(args.b15m_train_budget_s),
                max(30.0, raw_budget_s - 60.0) if math.isfinite(raw_budget_s) else float(args.b15m_train_budget_s),
                max(45.0, float(args.b15m_hard_wall_s) - t_setup_done - 52.0),
            )
            if bool(args.preflight_all_arms):
                my_arm_specs = [dict(s) for s in BA.ARM_SPECS]
                expected_n_arms = len(BA.ARM_SPECS)
            elif int(args.single_arm_idx) >= 0:
                my_arm_specs = [dict(BA.ARM_SPECS[int(args.single_arm_idx) % len(BA.ARM_SPECS)])]
                expected_n_arms = 1
            else:
                my_arm_specs = [dict(BA.ARM_SPECS[global_rank_env % len(BA.ARM_SPECS)])]
                expected_n_arms = min(len(BA.ARM_SPECS), max(1, world_env))
        else:
            B_final = max(world_ddp, (int(args.batch) // world_ddp) * world_ddp)
            if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
                B3 = (B_final * 2) if (int(args.layers) <= 12 and int(args.hidden) <= 1024 and int(args.mlp_dim) <= 2048) else B_final
                stages_common = [
                    (max(128, T_final // 2), B_final * 2, float(args.stage1_end)),
                    (T_final, B_final, float(args.stage2_end)),
                    (T_final, B3, 2.0),
                ]
            else:
                stages_common = [(T_final, B_final, 2.0)]
            if smoke_mode:
                milestone_tokens = [max(256, stages_common[0][0] * stages_common[0][1] * 2)]
            elif bool(args.sub10_proxy):
                milestone_tokens = [
                    int(round(float(x.strip()) * 1024 * 1024))
                    for x in args.sub10_milestones_mitok.split(",")
                    if x.strip()
                ]
            else:
                milestone_tokens = [
                    int(round(float(x.strip()) * 1_000_000_000.0))
                    for x in args.ddp_milestones_gitok.split(",")
                    if x.strip()
                ]
            raw_eff = raw_budget_s if math.isfinite(raw_budget_s) else 8600.0
            eff_wall_budget_s = (
                min(float(raw_eff), float(args.target_train_wall))
                if float(args.target_train_wall) > 0.0
                else float(raw_eff)
            )
            if smoke_mode or int(args.max_steps) > 0:
                reserve_s = 0.0
            elif ensemble_ddp_mode and float(args.post_reserve_s) == 65.0 and raw_eff >= 600.0:
                reserve_s = 105.0
            else:
                reserve_s = float(args.post_reserve_s)
            wall_loop_deadline_s = max(35.0, eff_wall_budget_s - reserve_s)
            shared_train_budget_s = max(30.0, wall_loop_deadline_s - t_setup_done)
            my_arm_specs = build_ensemble_arm_specs_from_cli(args)
            expected_n_arms = len(my_arm_specs)

        if global_rank_env == 0:
            print(
                f"[setup_done] wall={t_setup_done:.2f}s b15m={int(b15m_mode)} world_env={world_env} "
                f"docs={retok_stats['n_docs']}/{retok_stats['n_total_docs']} toks={retok_stats['total_toks']/1e6:.2f}M "
                f"sys_macros={plan_obj.get('sys_macro_count', 0)} res_ready={int(res_flags_ready_init)} "
                f"extra_on={int(live_extra_ref[0] is not None)} "
                f"seen_eval={eval_groups['seen']['n_docs']}({eval_groups['seen']['total_bytes']}B) "
                f"unseen_val={eval_groups['unseen']['n_docs']}({eval_groups['unseen']['total_bytes']}B) "
                f"sel={eval_groups['sel']['n_docs']}({eval_groups['sel']['total_bytes']}B) "
                f"shared_train_budget={shared_train_budget_s:.1f}s stages={stages_common} "
                f"surf_cov={surf_stats['n_covered_vocab']} rare={plan_obj['rare_stats']['n_rare_vocab']} "
                f"ref_3g={plan_obj['ref_stats'].get('n_uniq_tg', 0)} dedup_frac={plan_obj['dedup_stats'].get('damped_tok_frac', 0.0)}",
                flush=True,
            )

        def train_single_arm(arm: dict) -> dict:
            arm_id = int(arm["arm_id"])
            arm_name = str(arm["name"])
            if bool(args.preflight_tiny):
                is_big = int(arm["layers"]) > 12
                m_layers = 3 if is_big else 2
                m_hidden = 256 if is_big else 128
                m_mlp_dim = 512 if is_big else 256
                m_heads = 4 if is_big else 2
                m_kv_heads = m_heads
                m_head_dim = 64
            else:
                m_layers = int(arm["layers"])
                m_hidden = int(arm["hidden"])
                m_mlp_dim = int(arm["mlp_dim"])
                m_heads = int(arm["heads"])
                m_kv_heads = int(arm.get("kv_heads", m_heads))
                m_head_dim = int(arm.get("head_dim", args.head_dim))
            ws_str = str(arm.get("window_schedule", args.window_schedule))
            m_win_sched = [int(x.strip()) for x in ws_str.split(",") if x.strip()] if ws_str else None
            m_seed = int(arm.get("seed", args.seed))
            m_lr_mult = float(arm.get("lr_mult", args.b15m_lr_mult if b15m_mode else args.lr_mult))
            m_budget_frac = float(arm.get("budget_frac", 1.0))
            m_is_last = bool(arm.get("is_last_member", True))
            m_budget_s = max(15.0, float(shared_train_budget_s) * m_budget_frac)
            m_max_steps = int(args.max_steps)

            if b15m_mode:
                arm_stages = stages_common
            else:
                m_batch_raw = int(arm.get("batch", args.batch))
                m_B_final = max(world_ddp, (m_batch_raw // world_ddp) * world_ddp)
                if args.prog_3stage and T_final >= 512 and (m_max_steps == 0 or m_max_steps >= 6):
                    m_B3 = (
                        (m_B_final * 2)
                        if (m_layers <= 12 and m_hidden <= 1024 and m_mlp_dim <= 2048)
                        else m_B_final
                    )
                    arm_stages = [
                        (max(128, T_final // 2), m_B_final * 2, float(args.stage1_end)),
                        (T_final, m_B_final, float(args.stage2_end)),
                        (T_final, m_B3, 2.0),
                    ]
                else:
                    arm_stages = [(T_final, m_B_final, 2.0)]

            muon_mode = str(arm.get("muon_mode", args.muon_mode))
            muon_sw_gamma_max = float(arm.get("muon_sw_gamma_max", args.muon_sw_gamma_max))
            emb_drop = float(arm.get("emb_drop", args.emb_drop))
            head_drop = float(arm.get("head_drop", args.head_drop))
            emb_wd = float(arm.get("emb_wd", args.emb_wd))
            bpe_p_split = float(arm.get("bpe_p_split", args.bpe_p_split))
            bpe_split_off_frac = float(arm.get("bpe_split_off_frac", args.bpe_split_off_frac))
            use_surface_embed = bool(arm.get("use_surface_embed", args.use_surface_embed))
            forge_rare_floor = float(arm.get("forge_rare_floor", args.forge_rare_floor))
            excess_alpha_max = float(arm.get("excess_alpha_max", args.excess_alpha_max))
            excess_ramp_start = float(arm.get("excess_ramp_start", args.excess_ramp_start))
            excess_off_start = float(arm.get("excess_off_start", args.excess_off_start))
            use_block_dedup = bool(arm.get("use_block_dedup", args.use_block_dedup))
            force_primary = bool(arm.get("force_primary", args.force_primary))
            swa_k = max(0, int(arm.get("swa_k", args.swa_k)))
            swa_start = float(arm.get("swa_start", args.swa_start))

            m_w_tool = float(arm.get("w_tool", args.w_tool))
            m_w_think = float(arm.get("w_think", args.w_think))
            m_w_user = float(arm.get("w_user", args.w_user))
            m_w_reply = (
                w_reply_probe if w_reply_probe != args.w_reply else float(arm.get("w_reply", args.w_reply))
            )
            m_w_copy_src = float(arm.get("w_copy_src", args.w_copy_src))
            anneal_min = (
                anneal_min_probe
                if anneal_min_probe != args.anneal_min
                else float(arm.get("anneal_min", args.anneal_min))
            )
            raw_amd = float(arm.get("anneal_min_dead", args.anneal_min_dead))
            raw_ams = float(arm.get("anneal_min_src", args.anneal_min_src))
            anneal_min_dead = raw_amd if raw_amd >= 0.0 else (1.0 if anneal_min >= 0.999 else 0.25)
            anneal_min_src = raw_ams if raw_ams >= 0.0 else (1.0 if anneal_min >= 0.999 else 0.50)

            g_prose = max(0.0, float(args.extra_prose_gate))
            g_ctx = max(0.0, float(args.extra_ctx_gate))
            w_dead_lut = torch.tensor(
                [
                    m_w_tool, 0.0, 0.0, m_w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    g_ctx * m_w_tool, 0.0, 0.0, g_prose * m_w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ],
                dtype=torch.float32, device=device,
            )
            w_ctx_lut = torch.tensor(
                [
                    0.0, args.w_sys, m_w_user, 0.0, m_w_reply, w_tc_shell_probe, 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, g_ctx * m_w_user, 0.0, g_prose * m_w_reply, g_prose * w_tc_shell_probe, 0.0, 0.0, 0.0, 0.0,
                ],
                dtype=torch.float32, device=device,
            )
            w_src_lut = torch.tensor(
                [
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, m_w_copy_src, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, m_w_copy_src, 0.0,
                ],
                dtype=torch.float32, device=device,
            )

            torch.manual_seed(m_seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(m_seed)

            m_layer_windows = []
            for l_i in range(m_layers):
                if m_win_sched:
                    w_raw = int(m_win_sched[l_i % len(m_win_sched)])
                    m_layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
                else:
                    pat = args.window_pattern.upper()
                    is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                    m_layer_windows.append(-1 if is_long else int(args.short_window))

            m_resampler = DS.GoldenEpochResampler(
                p_inc, repo_ids, holdout_set, seed=m_seed + 777, force_primary=force_primary
            )
            resampler_box = [m_resampler]

            def pack_fn(T_stage: int, ep: int):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return DS.pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler_box[0], sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw,
                    epoch=ep,
                    layer_windows=m_layer_windows,
                )

            epoch_cache = {}
            for (T_s, _, _) in arm_stages:
                if (T_s, 0) not in epoch_cache:
                    epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

            mcfg = dict(
                M.CONFIG,
                vocab=ctok.vocab_size,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                layers=m_layers,
                hidden=m_hidden,
                mlp_dim=m_mlp_dim,
                heads=m_heads,
                kv_heads=m_kv_heads,
                gate_groups=args.gate_groups,
                head_dim=m_head_dim,
                rope_dim=args.rope_dim,
                seq_len=T_final,
                short_window=args.short_window,
                window_pattern=args.window_pattern,
                window_schedule=m_win_sched,
                rope_theta=args.rope_theta,
                unet_skips=bool(args.unet_skips),
                global_shift_nope=bool(args.global_shift_nope),
                diag_beta_low=args.diag_beta_low,
                diag_beta_high=args.diag_beta_high,
                use_head_arb=bool(args.use_head_arb),
                use_holo=bool(args.use_holo),
                use_lexmix_v=bool(args.use_lexmix_v),
                use_ssmax=bool(args.use_ssmax),
                use_attn_sink=bool(args.use_attn_sink),
                use_recency=bool(args.use_recency),
                use_lexsym_init=bool(args.use_lexsym_init),
                s_iso_init=float(args.s_iso_init),
                ctw0_diag_init=float(args.ctw0_diag_init),
                ctw0_bias_init=float(args.ctw0_bias_init),
                holo_gammas=holo_gammas,
                atom_init=float(args.atom_init),
                emb_drop=emb_drop,
                use_surface_embed=use_surface_embed,
                surface_sizes=list(surf_sizes) if use_surface_embed else [2, 2, 2, 2],
            )
            model = M.MHGAU(mcfg).to(device)
            model.reset_parameters(m_seed)
            if use_surface_embed and model.surface_embed is not None:
                model.surface_embed.bind_groups(surf_rows_cpu, surf_sizes)
            model.train()

            _, fa3_glob, fa3_win = M.get_fa3_caps(mcfg["heads"], mcfg["kv_heads"], mcfg["head_dim"])
            smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, m_hidden, device) if args.smem_ce else False

            base_scale = (512.0 / m_hidden) ** 0.5 * m_lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale

            opt = OZ.ShardedSplitMuonH(
                model,
                rank=rank_ddp,
                world=world_ddp,
                horizon_b2=bool(args.horizon_b2),
                mom_warm_steps=200,
                emb_wd=emb_wd,
                muon_mode=muon_mode,
                muon_sw_gamma_max=muon_sw_gamma_max,
                peak_lr_ref=peak_lr,
            )
            if args.compile and device.type == "cuda":
                OZ.compile_optim_helpers(muon_mode=muon_mode)
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, args.rope_theta, device)

            max_local_toks = max((B_s // world_ddp) * T_s for (T_s, B_s, _) in arm_stages)
            use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
            mtp_cap = min(int(args.mtp_cap), max_local_toks)
            if use_mtp:
                mtp_mod = ToolCallMTPAdapter(m_hidden, eps=mcfg["eps"]).to(device)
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
                    chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
                )
                mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
            else:
                mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
                mtp_params = []

            ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world_ddp
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]
            head_works = []

            arm_ref_mmap = ref_mmap if excess_alpha_max > 0.0 else None
            arm_dedup_mmap = dedup_mmap if use_block_dedup else None
            arm_left_lut = left_lut if bpe_p_split > 0.0 else None
            arm_right_lut = right_lut if bpe_p_split > 0.0 else None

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
                ex_alpha_cur = compute_excess_alpha(
                    t_frac, excess_alpha_max, ramp_start=excess_ramp_start, off_start=excess_off_start
                )
                return af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, ex_alpha_cur

            def run_step(
                batch_tuple,
                lr_cur: float,
                adam_lr_cur: float,
                af_cur: float,
                mom_cd_cur: float,
                t_frac_cur: float = 0.0,
                batch_mult: float = 1.0,
            ):
                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid, ref_in, dedup_in = batch_tuple
                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, ex_alpha_cur = (
                    compute_aux_schedules(t_frac_cur)
                )

                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )
                w_base = w_lut_cur.index_select(0, cat_idx)

                # Arm 6: Cross-session 64-token block context deduplication (`1 / sqrt(c)` on context categories)
                if use_block_dedup and dedup_in is not None:
                    is_ctx_cat = ctx_floor_cat_lut.index_select(0, cat_idx)
                    w_base = torch.where(is_ctx_cat, w_base * dedup_in.float(), w_base)

                # Arm 4: MiniMax Forge rare-identifier context floor (`w >= forge_rare_floor` on `< median`-freq tokens)
                if forge_rare_floor > 0.0:
                    is_rare_ctx = rare_lut_gpu.index_select(0, tgt) & ctx_floor_cat_lut.index_select(0, cat_idx)
                    w_base = torch.where(is_rare_ctx, torch.clamp_min(w_base, forge_rare_floor), w_base)

                w_tot = w_base * vf
                a_mask = (
                    (cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)
                    | (cat_tgt == 16) | (cat_tgt == 17) | (cat_tgt == 19)
                ).to(torch.float32) * vf

                if beta_conj_cur > 0.0:
                    raw_phi = phi_lut_gpu.index_select(0, tgt)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                    conj_tgt = torch.where(use_conj, raw_phi, -1)
                else:
                    conj_tgt = None

                ref_f32 = ref_in.float().contiguous() if (ex_alpha_cur > 0.0 and ref_in is not None) else None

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
                    if (use_ddp and world_ddp > 1)
                    else None
                )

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
                if head_drop > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop, training=True)

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True,
                    ref_f32, ex_alpha_cur, float(args.z_loss),
                )

                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_det = model.embed.weight.detach()
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = emb_det.index_select(0, tgt.index_select(0, idx2))
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False,
                            None, 0.0,
                        )
                        total_loss = total_loss + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        e1_3 = emb_det.index_select(0, tgt.index_select(0, idx3))
                        e2_3 = emb_det.index_select(0, tgt.index_select(0, idx3 + 1))
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False,
                            None, 0.0,
                        )
                        total_loss = total_loss + lam3_cur * loss3

                total_loss.backward()

                mtp_work = None
                if mtp_active and use_ddp and world_ddp > 1:
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            if p.grad is not None:
                                fv.copy_(p.grad)
                            p.grad = fv
                    mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

                if not use_direct_leaf:
                    for l_idx, blk in enumerate(model.layers):
                        w_uvqk_leaf, wo_leaf, w_gu_leaf, w_down_leaf = opt.bf16_layer_views[l_idx]
                        g_uvqk = torch.cat(
                            [blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0
                        )
                        w_uvqk_leaf.grad = g_uvqk
                        wo_leaf.grad = blk.w_o.weight.grad
                        if blk.mlp_dim > 0 and w_gu_leaf is not None:
                            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                            w_down_leaf.grad = blk.w_down.weight.grad
                    if opt.w_ve_all_leaf is not None:
                        opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                    for p in opt.muon_params:
                        p.grad = None

                eff_bm = (0.25 * batch_mult) if b15m_mode else batch_mult
                st = opt.step(
                    lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                    mom_cd_frac=mom_cd_cur, batch_mult=eff_bm,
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

            # Unclocked Peak `(T_max, B_at_T_max)` Memory Guard FIRST (`KNOWN_FAILURES.md` #6) + stage warmup
            init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            warm_order = list(reversed(list(enumerate(arm_stages)))) if device.type == "cuda" else [(0, arm_stages[0])]
            for s_i, (T_s, B_s, _) in warm_order:
                n_warm = 2 if (s_i == len(arm_stages) - 1 and args.compile and device.type == "cuda") else 1
                warm_tf = 0.25 if excess_alpha_max > 0.0 else (0.05 if s_i < 2 else 0.80)
                warm_loader = DS.StageLoader(
                    toks, cats_mmap, T_s, B_s, rank_ddp, world_ddp, m_seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    ref_mmap=arm_ref_mmap, dedup_mmap=arm_dedup_mmap,
                    left_lut=arm_left_lut, right_lut=arm_right_lut, p_split=bpe_p_split,
                    ctx_warmup=int(args.ctx_warmup),
                )
                for _ in range(n_warm):
                    b_warm = warm_loader.next(device)
                    run_step(b_warm, 0.0, 0.0, 1.0, 0.0, t_frac_cur=warm_tf)
                warm_loader.stop()

            peak_guard_gb = (torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if device.type == "cuda" else 0.0

            model.load_state_dict(init_sd)
            del init_sd
            if use_mtp and init_mtp_sd is not None:
                mtp_mod.load_state_dict(init_mtp_sd)
                del init_mtp_sd
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
            torch.manual_seed(m_seed + 9001)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(m_seed + 9001)

            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = arm_stages[0]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            loader = DS.StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank_ddp, world_ddp, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0, autostart=False,
                ref_mmap=arm_ref_mmap, dedup_mmap=arm_dedup_mmap,
                left_lut=arm_left_lut, right_lut=arm_right_lut, p_split=bpe_p_split,
                ctx_warmup=int(args.ctx_warmup),
            )
            active_loader_ref[0] = loader

            mounted_extra_chunks = 0
            res_flags_applied = bool(res_flags_ready_init)
            cd_res1_applied = False
            cur_meta = (res_loc_init, repos_loc_init, insts_loc_init, langs_loc_init)
            stable_end_frac = max(0.0, 1.0 - float(args.wsd_decay))
            use_extra_flag = bool(args.use_extra_stream) and (not b15m_mode)
            p_extra_max = float(args.extra_mix_max) if use_extra_flag else 0.0
            p_extra_end = (
                (
                    float(args.extra_mix_end)
                    if float(args.extra_mix_end) >= 0.0
                    else (0.25 if bool(args.sub10_proxy) else 0.05)
                )
                if use_extra_flag
                else 0.0
            )
            cur_p_extra = 0.0
            cur_tier0_only = False
            live_meta_pkl = os.path.join(tmp_dir, "train_meta_live.pkl")

            def _sync_data_plane(t_frac_now: float, step_now: int):
                nonlocal mounted_extra_chunks, res_flags_applied, cd_res1_applied, cur_meta, cur_p_extra, cur_tier0_only
                if b15m_mode:
                    return
                r0_ext = int(mounted_extra_chunks)
                r0_res = 1 if res_flags_applied else 0
                r0_cd = 1 if (bool(args.res1_cooldown) and t_frac_now >= stable_end_frac) else 0
                if rank_ddp == 0:
                    try:
                        if (not res_flags_applied) and (live_meta_ref[0] is not None):
                            done_m, raw_m, ms_dt, _ = live_meta_ref[0].poll_and_join_if_done()
                            if done_m:
                                live_meta_ref[0].close()
                                live_meta_ref[0] = None
                                if raw_m is not None:
                                    raw_langs = raw_m[3] if len(raw_m) >= 4 else ([""] * len(raw_m[0]))
                                    if doc_indices is not None and len(doc_indices) != len(raw_m[0]):
                                        idx_np = np.asarray(doc_indices, dtype=np.int64)
                                        m_tup = (
                                            raw_m[0][idx_np].astype(np.int8),
                                            [raw_m[1][int(i)] for i in idx_np],
                                            [raw_m[2][int(i)] for i in idx_np],
                                            [raw_langs[int(i)] for i in idx_np],
                                        )
                                    else:
                                        m_tup = (
                                            raw_m[0].astype(np.int8),
                                            list(raw_m[1]),
                                            list(raw_m[2]),
                                            list(raw_langs),
                                        )
                                    with open(live_meta_pkl + ".tmp", "wb") as fmp:
                                        pickle.dump(m_tup, fmp, protocol=pickle.HIGHEST_PROTOCOL)
                                    os.replace(live_meta_pkl + ".tmp", live_meta_pkl)
                                    r0_res = 1
                                    print(f"[meta_hotswap] async sessions.jsonl.gz scan finished at step={step_now} ({ms_dt:.1f}s)", flush=True)
                        if use_extra_flag:
                            k_scan = int(mounted_extra_chunks)
                            while k_scan < 128:
                                if os.path.isfile(os.path.join(tmp_dir, f"extra_c{k_scan:03d}.done.json")):
                                    k_scan += 1
                                else:
                                    break
                            r0_ext = k_scan
                    except Exception:
                        traceback.print_exc()

                sync_hdr = torch.tensor([r0_ext, r0_res, r0_cd, 0], dtype=torch.int64, device=device)
                if use_ddp and world_ddp > 1:
                    dist.broadcast(sync_hdr, src=0)
                n_ext_now = int(sync_hdr[0].item())
                res_now = int(sync_hdr[1].item())
                cd_now = int(sync_hdr[2].item())

                if n_ext_now > mounted_extra_chunks:
                    prev_ext = mounted_extra_chunks
                    mounted_extra_chunks = loader.mount_extra_chunks_up_to(tmp_dir, n_ext_now)
                    if rank_ddp == 0 and mounted_extra_chunks > prev_ext:
                        print(
                            f"[extra_mount] step={step_now} tf={t_frac_now:.3f} chunks={prev_ext}->{mounted_extra_chunks}",
                            flush=True,
                        )

                replan = False
                if (not res_flags_applied) and res_now == 1:
                    try:
                        with open(live_meta_pkl, "rb") as fmp:
                            cur_meta = pickle.load(fmp)
                        res_flags_applied = True
                        replan = True
                    except Exception:
                        traceback.print_exc()
                if (not cd_res1_applied) and cd_now == 1:
                    cd_res1_applied = True
                    replan = True

                if replan:
                    eff_ta = (
                        max(float(args.tier_a_frac), float(args.cd_tier_a_frac))
                        if cd_res1_applied
                        else float(args.tier_a_frac)
                    )
                    eff_r0 = float(args.cd_res0_rel) if cd_res1_applied else float(args.res0_rel)
                    p_inc_new, repo_ids_new, sel_stats_new = DS.compute_selection_plan(
                        offs,
                        cur_meta,
                        prompt_hashes,
                        holdout_set,
                        T=T_final,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        tier_a_frac=eff_ta,
                        repo_alpha=args.repo_alpha,
                        res0_rel=eff_r0,
                        dup_rel=args.dup_rel,
                    )
                    resampler_box[0] = DS.GoldenEpochResampler(
                        p_inc_new,
                        repo_ids_new,
                        holdout_set,
                        seed=m_seed + (1777 if cd_res1_applied else 777),
                        force_primary=force_primary,
                    )
                    loader.update_pack_fn(pack_fn)
                    if rank_ddp == 0:
                        print(
                            f"[plan_update] step={step_now} tf={t_frac_now:.3f} cd_res1={int(cd_res1_applied)} "
                            f"res_ready={int(res_flags_applied)} res0_rel={eff_r0:.2f} tier_a={eff_ta:.2f} "
                            f"kept_M={sel_stats_new.get('exp_kept_M', 0.0)} pos_pool={sel_stats_new.get('n_pos_pool', 0)}",
                            flush=True,
                        )

                if mounted_extra_chunks > 0:
                    if t_frac_now <= stable_end_frac:
                        cur_p_extra = p_extra_max
                        cur_tier0_only = False
                    else:
                        u_cd = min(1.0, max(0.0, (t_frac_now - stable_end_frac) / max(1e-6, 1.0 - stable_end_frac)))
                        cos_w = 0.5 * (1.0 + math.cos(math.pi * u_cd))
                        cur_p_extra = p_extra_end + (p_extra_max - p_extra_end) * cos_w
                        cur_tier0_only = bool(args.cd_extra_tier0_only)
                    loader.set_mix_state(cur_p_extra, tier0_only=cur_tier0_only)

            _sync_data_plane(0.0, 0)
            loader.start()
            first_batch = loader.next(device)

            n_params = sum(p.numel() for p in model.parameters())
            if rank_ddp == 0:
                print(
                    f"[arm_init a{arm_id}:{arm_name}] wall={time.perf_counter()-t_wall0:.1f}s "
                    f"L={m_layers} D={m_hidden} mlp={m_mlp_dim} params={n_params/1e6:.2f}M "
                    f"muon={muon_mode} peak_guard={peak_guard_gb:.2f}GB FA3=({fa3_glob},{fa3_win}) smem_ce={smem_ok} "
                    f"extra_chunks0={mounted_extra_chunks} p_extra0={cur_p_extra:.2f}",
                    flush=True,
                )

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            ctrl_init = torch.tensor([0.0, float(m_budget_s)], dtype=torch.float32, device=device)
            if rank_ddp == 0:
                try:
                    arm_c0 = float(clock.total())
                    eff_mb = float(m_budget_s)
                    if (not b15m_mode) and m_is_last and m_max_steps == 0:
                        t_pre_loop = time.perf_counter() - t_wall0
                        est_curve_s = 0.0 if smoke_mode else (1.25 * float(len(milestone_tokens)))
                        rem_wall = float(wall_loop_deadline_s) - t_pre_loop - est_curve_s
                        if ensemble_ddp_mode:
                            rem_wall = (
                                float(eff_wall_budget_s)
                                - t_pre_loop
                                - max(25.0, 0.35 * float(reserve_s))
                            )
                        eff_mb = max(30.0, min(eff_mb, rem_wall))
                    ctrl_init[0] = arm_c0
                    ctrl_init[1] = eff_mb
                except Exception:
                    traceback.print_exc()
            if use_ddp:
                dist.broadcast(ctrl_init, src=0)
            arm_clock0 = float(ctrl_init[0].item())
            m_budget_s = float(ctrl_init[1].item())
            ctrl_t = torch.zeros(2, dtype=torch.float32, device=device)
            wall_elapsed_s = time.perf_counter() - t_wall0

            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            elapsed_s = 0.0
            avg_dt = 0.04
            last_sync_step = 0
            last_sync_tot = 0.0
            bpe_split_active = bpe_p_split > 0.0

            swa_wide_k = 0 if b15m_mode else max(0, int(getattr(args, "swa_wide_k", 0)))
            swa_wide_start = float(getattr(args, "swa_wide_start", 0.58))
            swa_pema_k = 0 if b15m_mode else max(0, int(getattr(args, "swa_pema_k", 0)))
            swa_pema_start = float(getattr(args, "swa_pema_start", 0.15))
            swa_pema_gamma = float(getattr(args, "swa_pema_gamma", 1.94))
            swa_tight_milestones = (
                [swa_start + (0.985 - swa_start) * (i / max(1, swa_k - 1)) for i in range(swa_k)]
                if swa_k >= 2
                else ([swa_start] if swa_k == 1 else [])
            )
            swa_wide_milestones = (
                [swa_wide_start + (0.985 - swa_wide_start) * (i / max(1, swa_wide_k - 1)) for i in range(swa_wide_k)]
                if swa_wide_k >= 2
                else ([swa_wide_start] if swa_wide_k == 1 else [])
            )
            swa_pema_milestones = (
                [swa_pema_start + (0.985 - swa_pema_start) * (i / max(1, swa_pema_k - 1)) for i in range(swa_pema_k)]
                if swa_pema_k >= 2
                else ([swa_pema_start] if swa_pema_k == 1 else [])
            )
            swa_tight_i = 0
            swa_wide_i = 0
            swa_pema_i = 0
            swa_tight_acc, swa_tight_norms, swa_tight_n = None, None, 0
            swa_wide_acc, swa_wide_norms, swa_wide_n = None, None, 0
            swa_pema_acc, swa_pema_norms, swa_pema_last_t, swa_pema_n = None, None, 0.0, 0

            ms_next_i = 0
            token_curve = []
            eff_corpus_toks = max(1.0, float(sel_stats.get("exp_kept_toks", args.b15m_subset_eff_toks)))

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                clock.start()

                if m_max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, m_max_steps))
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, m_budget_s))

                if bpe_split_active and t_frac_sched >= bpe_split_off_frac:
                    loader.set_p_split(0.0)
                    bpe_split_active = False

                lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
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
                adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))

                loss, st = run_step(
                    batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult,
                )

                go = clock.stop()

                next_tight_frac = swa_tight_milestones[swa_tight_i] if swa_tight_i < len(swa_tight_milestones) else 2.0
                next_wide_frac = swa_wide_milestones[swa_wide_i] if swa_wide_i < len(swa_wide_milestones) else 2.0
                next_pema_frac = swa_pema_milestones[swa_pema_i] if swa_pema_i < len(swa_pema_milestones) else 2.0
                next_swa_frac = min(next_tight_frac, next_wide_frac, next_pema_frac)
                hit_tok_ms = (ms_next_i < len(milestone_tokens)) and (total_tokens >= milestone_tokens[ms_next_i])
                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (not go)
                    or hit_tok_ms
                    or (cur_stage_idx + 1 < len(arm_stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                    or (next_swa_frac < 1.5 and t_frac_sched >= next_swa_frac - 0.015)
                    or (m_max_steps == 0 and elapsed_s >= max(0.0, m_budget_s - 20.0))
                )
                if near_boundary:
                    ctrl_t[0] = float(elapsed_s)
                    ctrl_t[1] = float(wall_elapsed_s)
                    if rank_ddp == 0:
                        try:
                            ctrl_t[0] = float(clock.total()) - arm_clock0
                            ctrl_t[1] = float(time.perf_counter() - t_wall0)
                        except Exception:
                            traceback.print_exc()
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_tot = float(ctrl_t[0].item())
                    wall_elapsed_s = float(ctrl_t[1].item())
                    if step > last_sync_step:
                        avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                    last_sync_tot = new_tot
                    last_sync_step = step
                    elapsed_s = new_tot

                    t_sync_frac = (
                        (step / float(max(1, m_max_steps)))
                        if m_max_steps > 0
                        else (elapsed_s / max(1.0, m_budget_s))
                    )
                    if (not b15m_mode) and (step == 1 or step % 32 == 0):
                        _sync_data_plane(t_sync_frac, step)
                    hit_tight = swa_tight_i < len(swa_tight_milestones) and t_sync_frac >= swa_tight_milestones[swa_tight_i]
                    hit_wide = swa_wide_i < len(swa_wide_milestones) and t_sync_frac >= swa_wide_milestones[swa_wide_i]
                    hit_pema = swa_pema_i < len(swa_pema_milestones) and t_sync_frac >= swa_pema_milestones[swa_pema_i]
                    if hit_tight or hit_wide or hit_pema:
                        opt.sync_fp32_to_model()
                        if hit_tight:
                            if rank_ddp == 0:
                                swa_tight_acc, swa_tight_norms = _accum_swa_snapshot(
                                    model, swa_tight_acc, swa_tight_norms
                                )
                            swa_tight_n += 1
                            while swa_tight_i < len(swa_tight_milestones) and t_sync_frac >= swa_tight_milestones[swa_tight_i]:
                                swa_tight_i += 1
                        if hit_wide:
                            if rank_ddp == 0:
                                swa_wide_acc, swa_wide_norms = _accum_swa_snapshot(
                                    model, swa_wide_acc, swa_wide_norms
                                )
                            swa_wide_n += 1
                            while swa_wide_i < len(swa_wide_milestones) and t_sync_frac >= swa_wide_milestones[swa_wide_i]:
                                swa_wide_i += 1
                        if hit_pema:
                            if rank_ddp == 0:
                                swa_pema_acc, swa_pema_norms, swa_pema_last_t = _accum_pema_snapshot(
                                    model, swa_pema_acc, swa_pema_norms, swa_pema_last_t, t_sync_frac, gamma=swa_pema_gamma
                                )
                            swa_pema_n += 1
                            while swa_pema_i < len(swa_pema_milestones) and t_sync_frac >= swa_pema_milestones[swa_pema_i]:
                                swa_pema_i += 1
                else:
                    elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt
                    wall_elapsed_s = wall_elapsed_s + avg_dt

                # Unclocked equal-token / equal-step live curve evaluation (`seen`, `unseen`, `gap`; 8-GPU sharded in DDP)
                if hit_tok_ms:
                    ev_t0 = time.perf_counter()
                    lv_views = opt.bf16_layer_views if use_direct_leaf else None
                    lv_ve = opt.w_ve_all_leaf if use_direct_leaf else None
                    hw_live = opt.head_act if use_direct_leaf else model.lm_head.weight
                    seen_ev = BA.evaluate_agentic_bpb_fast(
                        model, hw_live, rope_cos, rope_sin, eval_groups["seen"],
                        device, ctok.eos_id, eot_id=eot_id,
                        bf16_layer_views=lv_views, w_ve_all_leaf=lv_ve,
                        rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
                    )
                    unseen_ev = BA.evaluate_agentic_bpb_fast(
                        model, hw_live, rope_cos, rope_sin, eval_groups["unseen"],
                        device, ctok.eos_id, eot_id=eot_id,
                        bf16_layer_views=lv_views, w_ve_all_leaf=lv_ve,
                        rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
                    )
                    ev_dt = time.perf_counter() - ev_t0
                    mitok_lbl = int(round(milestone_tokens[ms_next_i] / (1024.0 * 1024.0)))
                    gap_v = float(unseen_ev["bpb"] - seen_ev["bpb"])
                    pt = {
                        "mitok": mitok_lbl,
                        "tokens": int(total_tokens),
                        "passes": round(total_tokens / eff_corpus_toks, 3),
                        "step": int(step),
                        "clock_s": round(elapsed_s, 2),
                        "t_frac": round(float(t_frac_sched), 3),
                        "lr": round(float(lr_cur), 6),
                        "seen_bpb": round(float(seen_ev["bpb"]), 6),
                        "unseen_bpb": round(float(unseen_ev["bpb"]), 6),
                        "gap_bpb": round(gap_v, 6),
                        "eval_s": round(ev_dt, 2),
                    }
                    token_curve.append(pt)
                    if rank_ddp == 0:
                        print(
                            f"[curve a{arm_id}:{arm_name}] {mitok_lbl:4d}MiTok (step={step:4d}, pass={pt['passes']:.2f}x, "
                            f"t={elapsed_s:5.1f}s, tf={pt['t_frac']:.2f}) seen={pt['seen_bpb']:.5f} "
                            f"unseen={pt['unseen_bpb']:.5f} gap={pt['gap_bpb']:+.5f} ({ev_dt:.2f}s)",
                            flush=True,
                        )
                    while ms_next_i < len(milestone_tokens) and total_tokens >= milestone_tokens[ms_next_i]:
                        ms_next_i += 1

                if rank_ddp == 0 and (step == 1 or step % args.log_every == 0 or not go):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                    print(
                        f"a{arm_id} step={step:4d} S{cur_stage_idx+1}({cur_T}x{cur_B}) "
                        f"t={elapsed_s:5.1f}s tok/s={stg_tok_s/1e3:.1f}K "
                        f"loss={float(loss.item()):.4f} args_nll={args_nll:.4f} lr={lr_cur:.5f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                hard_wall_exceeded = (
                    (
                        b15m_mode
                        and m_max_steps == 0
                        and (not bool(args.preflight_all_arms))
                        and ((time.perf_counter() - t_wall0) >= float(args.b15m_hard_wall_s))
                    )
                    or (
                        (not b15m_mode)
                        and m_max_steps == 0
                        and near_boundary
                        and (wall_elapsed_s >= float(wall_loop_deadline_s))
                    )
                )
                stop_wall = (m_max_steps == 0 and (elapsed_s >= m_budget_s or hard_wall_exceeded))
                if not go or stop_wall or (m_max_steps > 0 and step >= m_max_steps):
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                    })
                    break

                t_frac_next = (
                    (step / float(max(1, m_max_steps)))
                    if m_max_steps > 0
                    else (elapsed_s / max(1.0, m_budget_s))
                )
                if cur_stage_idx + 1 < len(arm_stages) and t_frac_next >= cur_end_frac:
                    if m_max_steps == 0 and not near_boundary:
                        ctrl_t[0] = float(elapsed_s)
                        ctrl_t[1] = float(wall_elapsed_s)
                        if rank_ddp == 0:
                            try:
                                ctrl_t[0] = float(clock.total()) - arm_clock0
                                ctrl_t[1] = float(time.perf_counter() - t_wall0)
                            except Exception:
                                traceback.print_exc()
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t[0].item())
                        wall_elapsed_s = float(ctrl_t[1].item())
                        last_sync_tot = elapsed_s
                        last_sync_step = step
                        t_frac_next = elapsed_s / max(1.0, m_budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state(loader.primary_steps_consumed(stage_steps))
                        stg_dt = max(1e-6, elapsed_s - stage_start_s)
                        stage_log.append({
                            "stage": cur_stage_idx + 1,
                            "T": cur_T,
                            "B": cur_B,
                            "steps": stage_steps,
                            "end_s": round(elapsed_s, 2),
                            "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        })
                        loader.stop()
                        active_loader_ref[0] = None
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = arm_stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        cur_ps = bpe_p_split if bpe_split_active else 0.0
                        loader = DS.StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank_ddp, world_ddp, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next, autostart=False,
                            ref_mmap=arm_ref_mmap, dedup_mmap=arm_dedup_mmap,
                            left_lut=arm_left_lut, right_lut=arm_right_lut, p_split=cur_ps,
                            ctx_warmup=int(args.ctx_warmup),
                        )
                        if mounted_extra_chunks > 0:
                            loader.mount_extra_chunks_up_to(tmp_dir, mounted_extra_chunks)
                            loader.set_mix_state(cur_p_extra, tier0_only=cur_tier0_only)
                        _sync_data_plane(t_frac_next, step)
                        loader.start()
                        active_loader_ref[0] = loader

            # Stop and join background StageLoader thread BEFORE CUDA sync (`KNOWN_FAILURES.md` #5)
            loader.stop()
            active_loader_ref[0] = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train_done = max(0.0, float(clock.total()) - arm_clock0) if rank_ddp == 0 else elapsed_s

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if device.type == "cuda":
                torch.cuda.empty_cache()

            model.eval()
            opt.sync_fp32_to_model()
            model._ws_dirty = True

            del opt
            if mtp_mod is not None:
                del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_zero_amask
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Evaluate pre-SWA (`final`) synchronously across all DDP ranks (`8x` faster, zero asymmetric rank-0 wait)
            ev_post_t0 = time.perf_counter()
            pre_seen = BA.evaluate_agentic_bpb_fast(
                model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["seen"],
                device, ctok.eos_id, eot_id=eot_id,
                rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
            )
            pre_unseen = BA.evaluate_agentic_bpb_fast(
                model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["unseen"],
                device, ctok.eos_id, eot_id=eot_id,
                rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
            )
            pre_sel = BA.evaluate_agentic_bpb_fast(
                model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["sel"],
                device, ctok.eos_id, eot_id=eot_id,
                rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
            )

            if use_ddp and world_ddp > 1:
                swa_cnt_sync = torch.tensor(
                    [int(swa_wide_n), int(swa_tight_n), int(swa_pema_n)], dtype=torch.int64, device=device
                )
                dist.broadcast(swa_cnt_sync, src=0)
                swa_wide_n = int(swa_cnt_sync[0].item())
                swa_tight_n = int(swa_cnt_sync[1].item())
                swa_pema_n = int(swa_cnt_sync[2].item())

            cand_specs = []
            if swa_pema_n >= 1:
                cand_specs.extend([
                    ("pema_chord", "pema", "chord", 0.0, 0.0),
                    ("pema_frob70", "pema", "frob", 0.0, 0.70),
                    ("pema_frob", "pema", "frob", 0.0, 1.0),
                ])
            if swa_wide_n >= 1:
                cand_specs.extend([
                    ("wide_frob", "wide", "frob", 0.0, 1.0),
                    ("wide_frob70", "wide", "frob", 0.0, 0.70),
                    ("wide_chord", "wide", "chord", 0.0, 0.0),
                    ("wide_blend75", "wide", "frob", 0.25, 1.0),
                ])
            if swa_tight_n >= 1:
                cand_specs.extend([
                    ("tight_frob", "tight", "frob", 0.0, 1.0),
                    ("tight_frob70", "tight", "frob", 0.0, 0.70),
                    ("tight_frob50", "tight", "frob", 0.0, 0.50),
                    ("tight_chord", "tight", "chord", 0.0, 0.0),
                ])
                if swa_wide_n == 0:
                    cand_specs.append(("tight_blend75", "tight", "frob", 0.25, 1.0))

            dtype_map = {k: v.dtype for k, v in model.state_dict().items()}
            final_sd_cpu = (
                {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}
                if (rank_ddp == 0 and len(cand_specs) > 0)
                else None
            )

            def _load_and_bcast_from_r0(sd_cpu_r0):
                if rank_ddp == 0 and sd_cpu_r0 is not None:
                    try:
                        model.load_state_dict({
                            k: v.to(device=device, dtype=dtype_map[k]) for k, v in sd_cpu_r0.items()
                        })
                    except Exception:
                        traceback.print_exc()
                if use_ddp and world_ddp > 1:
                    for p in model.parameters():
                        dist.broadcast(p.data, src=0)
                if getattr(model, "surface_embed", None) is not None:
                    model.surface_embed.zero_pad_rows_()
                model._ws_dirty = True

            best_name = "final"
            best_sel = pre_sel
            best_sd_cpu = final_sd_cpu
            cand_sel_scores = {"final": round(float(pre_sel["bpb"]), 6)}

            for c_name, win_kind, head_mode, blend_f, sph_a in cand_specs:
                cand_sd_cpu = None
                if rank_ddp == 0:
                    try:
                        if win_kind == "pema":
                            cand_sd_cpu = _build_pema_candidate_sd(
                                final_sd_cpu, swa_pema_acc, swa_pema_norms, swa_pema_last_t,
                                gamma=swa_pema_gamma, head_mode=head_mode, sphere_alpha=sph_a,
                            )
                        else:
                            acc_src, norm_src, n_src = (
                                (swa_wide_acc, swa_wide_norms, swa_wide_n)
                                if win_kind == "wide"
                                else (swa_tight_acc, swa_tight_norms, swa_tight_n)
                            )
                            cand_sd_cpu = _build_swa_candidate_sd(
                                final_sd_cpu, acc_src, norm_src, n_src,
                                head_mode=head_mode, blend_final=blend_f, sphere_alpha=sph_a,
                            )
                    except Exception:
                        traceback.print_exc()
                        cand_sd_cpu = final_sd_cpu
                _load_and_bcast_from_r0(cand_sd_cpu)
                c_sel = BA.evaluate_agentic_bpb_fast(
                    model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["sel"],
                    device, ctok.eos_id, eot_id=eot_id,
                    rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
                )
                cand_sel_scores[c_name] = round(float(c_sel["bpb"]), 6)
                if float(c_sel["bpb"]) < float(best_sel["bpb"]):
                    best_name = c_name
                    best_sel = c_sel
                    if rank_ddp == 0:
                        best_sd_cpu = cand_sd_cpu
                elif cand_sd_cpu is not final_sd_cpu:
                    del cand_sd_cpu

            if len(cand_specs) > 0:
                _load_and_bcast_from_r0(best_sd_cpu)

            cal_tau = 1.0
            cal_applied = False
            cal_sel_gain = 0.0
            if (not b15m_mode) and bool(args.swa_cal_temp):
                best_sel_before_cal = float(best_sel["bpb"])
                cal_tau, cal_applied, cal_sel = BA.calibrate_head_temperature_fast(
                    model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["sel"], best_sel,
                    device, ctok.eos_id, eot_id=eot_id,
                    rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
                    min_gain=float(args.swa_cal_min_gain),
                )
                if cal_applied:
                    with torch.no_grad():
                        w_new = (model.lm_head.weight.detach().float() * (1.0 / cal_tau)).to(dtype=model.lm_head.weight.dtype)
                        model.lm_head.weight.copy_(w_new)
                        model._ws_dirty = True
                    cal_sel_gain = round(best_sel_before_cal - float(cal_sel["bpb"]), 6)
                    best_sel = cal_sel

            use_nonfinal_flag = 1 if ((len(cand_specs) > 0 and best_name != "final") or cal_applied) else 0
            if use_ddp and world_ddp > 1:
                nf_t = torch.tensor([use_nonfinal_flag], dtype=torch.int64, device=device)
                dist.broadcast(nf_t, src=0)
                use_nonfinal_flag = int(nf_t.item())
            if use_nonfinal_flag:
                post_seen = BA.evaluate_agentic_bpb_fast(
                    model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["seen"],
                    device, ctok.eos_id, eot_id=eot_id,
                    rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
                )
                post_unseen = BA.evaluate_agentic_bpb_fast(
                    model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["unseen"],
                    device, ctok.eos_id, eot_id=eot_id,
                    rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
                )
                post_sel = best_sel
            else:
                post_seen, post_unseen, post_sel = pre_seen, pre_unseen, pre_sel

            ev_post_dt = time.perf_counter() - ev_post_t0
            swa_info = {
                "enabled": bool(best_name != "final" or cal_applied),
                "winner": best_name,
                "cal_tau": round(float(cal_tau), 4),
                "cal_applied": bool(cal_applied),
                "cal_sel_gain": float(cal_sel_gain),
                "n_tight_snaps": int(swa_tight_n),
                "n_wide_snaps": int(swa_wide_n),
                "n_pema_snaps": int(swa_pema_n),
                "cand_sel_bpb": cand_sel_scores,
                "pre_seen_bpb": round(float(pre_seen["bpb"]), 6),
                "pre_unseen_bpb": round(float(pre_unseen["bpb"]), 6),
                "pre_sel_bpb": round(float(pre_sel["bpb"]), 6),
                "post_seen_bpb": round(float(post_seen["bpb"]), 6),
                "post_unseen_bpb": round(float(post_unseen["bpb"]), 6),
                "post_sel_bpb": round(float(post_sel["bpb"]), 6),
                "swa_unseen_gain": round(float(pre_unseen["bpb"] - post_unseen["bpb"]), 6),
                "post_eval_s": round(ev_post_dt, 2),
            }
            if rank_ddp == 0 and (len(cand_specs) > 0 or cal_applied):
                print(
                    f"[swa_select a{arm_id}:{arm_name}] winner={best_name} tau={cal_tau:.2f}(cal={int(cal_applied)}) "
                    f"unseen_gain={swa_info['swa_unseen_gain']:+.5f} cands={cand_sel_scores} ({ev_post_dt:.2f}s)",
                    flush=True,
                )
            del swa_tight_acc, swa_tight_norms, swa_wide_acc, swa_wide_norms, swa_pema_acc, swa_pema_norms, final_sd_cpu, best_sd_cpu

            # Fold compile-away `SurfaceEmbed` into `embed.weight` (`0` inference cost, `0.0` diff)
            surface_fold_diff = 0.0
            mcfg_export = dict(mcfg)
            if getattr(model, "surface_embed", None) is not None:
                surface_fold_diff = model.surface_embed.fold_into_embedding_(model.embed.weight)
                model.surface_embed = None
                mcfg_export["use_surface_embed"] = False
                model._ws_dirty = True

            ens_lps = None
            if ensemble_ddp_mode:
                lp_seen = BA.collect_target_logprobs_fast(
                    model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["seen"],
                    device, ctok.eos_id, eot_id=eot_id,
                    rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
                )
                lp_unseen = BA.collect_target_logprobs_fast(
                    model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["unseen"],
                    device, ctok.eos_id, eot_id=eot_id,
                    rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
                )
                lp_sel = BA.collect_target_logprobs_fast(
                    model, model.lm_head.weight, rope_cos, rope_sin, eval_groups["sel"],
                    device, ctok.eos_id, eot_id=eot_id,
                    rank_ddp=rank_ddp, world_ddp=world_ddp, use_ddp=use_ddp,
                )
                if rank_ddp == 0:
                    ens_lps = {"seen": lp_seen, "unseen": lp_unseen, "sel": lp_sel}

            if rank_ddp == 0:
                if b15m_mode:
                    arm_out_dir = os.path.join(tmp_dir, f"arm_{arm_id}_ckpt")
                elif ensemble_ddp_mode:
                    arm_out_dir = os.path.join(args.out, f"member_{arm_id}")
                else:
                    arm_out_dir = args.out
                os.makedirs(arm_out_dir, exist_ok=True)
                torch.save(model.state_dict(), os.path.join(arm_out_dir, "model.pt"))
                arm_summary = {
                    "arm_id": arm_id,
                    "name": arm_name,
                    "params_M": round(n_params / 1e6, 2),
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "passes": round(total_tokens / eff_corpus_toks, 3),
                    "clock_s": round(t_train_done, 3),
                    "tokens_per_s": int(round(total_tokens / max(1e-6, t_train_done))),
                    "peak_guard_gb": round(peak_guard_gb, 3),
                    "surface_fold_diff": float(surface_fold_diff),
                    "stages": stage_log,
                    "swa": swa_info,
                    "token_curve": token_curve,
                    "pre_seen_bpb": round(float(pre_seen["bpb"]), 6),
                    "pre_unseen_bpb": round(float(pre_unseen["bpb"]), 6),
                    "pre_gap_bpb": round(float(pre_unseen["bpb"] - pre_seen["bpb"]), 6),
                    "pre_sel_bpb": round(float(pre_sel["bpb"]), 6),
                    "final_seen_bpb": round(float(post_seen["bpb"]), 6),
                    "final_unseen_bpb": round(float(post_unseen["bpb"]), 6),
                    "final_gap_bpb": round(float(post_unseen["bpb"] - post_seen["bpb"]), 6),
                    "final_sel_bpb": round(float(post_sel["bpb"]), 6),
                }
                cfg_out = {
                    "model": mcfg_export,
                    "tokenizer_path": tok_src_path,
                    "arm_spec": arm,
                    "train_summary": arm_summary,
                }
                _atomic_write_json(os.path.join(arm_out_dir, "config.json"), cfg_out)

                print(
                    f"[arm_done a{arm_id}:{arm_name}] steps={step} toks={total_tokens/1e6:.2f}M({arm_summary['passes']:.2f}x) "
                    f"clock={t_train_done:.1f}s pre=(seen={arm_summary['pre_seen_bpb']:.5f},unseen={arm_summary['pre_unseen_bpb']:.5f},"
                    f"gap={arm_summary['pre_gap_bpb']:+.5f}) post=(seen={arm_summary['final_seen_bpb']:.5f},"
                    f"unseen={arm_summary['final_unseen_bpb']:.5f},gap={arm_summary['final_gap_bpb']:+.5f},"
                    f"sel={arm_summary['final_sel_bpb']:.5f}) fold_diff={surface_fold_diff:.2e}",
                    flush=True,
                )

                res_payload = dict(
                    arm_summary,
                    ckpt_dir=arm_out_dir,
                    ens_lps=ens_lps,
                    unseen_doc_bits=[float(x) for x in post_unseen["doc_bits"].tolist()],
                    unseen_doc_bytes=[int(x) for x in post_unseen["doc_bytes"].tolist()],
                    pre_unseen_doc_bits=[float(x) for x in pre_unseen["doc_bits"].tolist()],
                    pre_unseen_doc_bytes=[int(x) for x in pre_unseen["doc_bytes"].tolist()],
                )
                if b15m_mode:
                    _atomic_write_json(
                        os.path.join(tmp_dir, f"arm_{arm_id}_result.json"),
                        {k: v for k, v in res_payload.items() if k != "ens_lps"},
                    )
            else:
                res_payload = {"arm_id": arm_id, "name": arm_name}

            del model, rope_cos, rope_sin
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return res_payload

        local_results = [train_single_arm(sp) for sp in my_arm_specs]

        # 3. In `b15m_screen=1`, Rank 0 aggregates all finished arms via atomic JSON files, prints full curves &
        #    2,000-resample paired bootstrap CIs, and exports the `sel_res1`-winning checkpoint to `args.out`.
        if b15m_mode:
            all_done_marker = os.path.join(tmp_dir, "_all_done.json")
            if global_rank_env == 0:
                t_agg0 = time.perf_counter()
                target_ids = (
                    [int(sp["arm_id"]) for sp in my_arm_specs]
                    if expected_n_arms == len(my_arm_specs)
                    else list(range(expected_n_arms))
                )
                gathered = {}
                while len(gathered) < len(target_ids):
                    for aid in target_ids:
                        if aid in gathered:
                            continue
                        rp = os.path.join(tmp_dir, f"arm_{aid}_result.json")
                        if os.path.isfile(rp):
                            try:
                                gathered[aid] = json.load(open(rp, "r", encoding="utf-8"))
                            except Exception:
                                pass
                    if len(gathered) >= len(target_ids):
                        break
                    if (time.perf_counter() - t_agg0) > 150.0:
                        print(f"[warn] rank 0 timed out waiting for arms; got {sorted(gathered.keys())}", flush=True)
                        break
                    time.sleep(0.2)

                ordered_arms = [gathered[k] for k in sorted(gathered.keys())]
                milestones_mitok = [int(round(m / (1024.0 * 1024.0))) for m in milestone_tokens]
                arm_results_for_boot = {}
                for r in ordered_arms:
                    ms_map = {int(pt["mitok"]): pt for pt in r.get("token_curve", [])}
                    arm_results_for_boot[int(r["arm_id"])] = {
                        "name": r["name"],
                        "params_M": float(r.get("params_M", 0.0)),
                        "steps": int(r["steps"]),
                        "tokens_M": float(r["total_tokens"]) / 1e6,
                        "passes": float(r["passes"]),
                        "train_s": float(r["clock_s"]),
                        "pre_swa": {
                            "seen": {"bpb": float(r["pre_seen_bpb"])},
                            "unseen": {
                                "bpb": float(r["pre_unseen_bpb"]),
                                "doc_bits": np.asarray(r["pre_unseen_doc_bits"], dtype=np.float64),
                                "doc_bytes": np.asarray(r["pre_unseen_doc_bytes"], dtype=np.int64),
                            },
                            "sel": {"bpb": float(r["pre_sel_bpb"])},
                        },
                        "post_swa": {
                            "seen": {"bpb": float(r["final_seen_bpb"])},
                            "unseen": {
                                "bpb": float(r["final_unseen_bpb"]),
                                "doc_bits": np.asarray(r["unseen_doc_bits"], dtype=np.float64),
                                "doc_bytes": np.asarray(r["unseen_doc_bytes"], dtype=np.int64),
                            },
                            "sel": {"bpb": float(r["final_sel_bpb"])},
                        },
                        "milestones": ms_map,
                    }

                boot_out = BA.compute_paired_bootstrap_report(arm_results_for_boot, milestones_mitok)
                boot_rows = boot_out["rows"]

                # Select winner strictly on disjoint `sel_res1` (`32` unseen-repo docs, zero bias on `unseen_val_res1`)
                winner = min(ordered_arms, key=lambda r: float(r["final_sel_bpb"]))
                win_ckpt = winner["ckpt_dir"]
                os.makedirs(args.out, exist_ok=True)
                shutil.copy2(os.path.join(win_ckpt, "model.pt"), os.path.join(args.out, "model.pt"))
                win_cfg = json.load(open(os.path.join(win_ckpt, "config.json"), "r", encoding="utf-8"))

                raw_sp = plan_obj.get("b15m_split_info") or {}
                safe_split_info = {
                    "n_train_repos": int(raw_sp.get("n_train_repos", 0)),
                    "n_unseen_repos": int(raw_sp.get("n_unseen_repos", 0)),
                    "est_raw_eff_M": float(raw_sp.get("est_raw_eff_M", 0.0)),
                    "n_seen_docs": int(len(raw_sp.get("seen_eval_docs", []))),
                    "n_unseen_docs": int(len(raw_sp.get("unseen_val_docs", []))),
                    "n_sel_docs": int(len(raw_sp.get("sel_docs", []))),
                }
                clean_arm_summaries = [
                    {
                        k: v
                        for k, v in r.items()
                        if k not in (
                            "unseen_doc_bits",
                            "unseen_doc_bytes",
                            "pre_unseen_doc_bits",
                            "pre_unseen_doc_bytes",
                            "ckpt_dir",
                        )
                    }
                    for r in ordered_arms
                ]
                screen_report = {
                    "winner_arm_id": int(winner["arm_id"]),
                    "winner_name": str(winner["name"]),
                    "winner_sel_bpb": float(winner["final_sel_bpb"]),
                    "winner_unseen_bpb": float(winner["final_unseen_bpb"]),
                    "winner_seen_bpb": float(winner["final_seen_bpb"]),
                    "winner_gap_bpb": float(winner["final_gap_bpb"]),
                    "seed": int(args.seed),
                    "setup_s": round(t_setup_done, 2),
                    "total_wall_s": round(time.perf_counter() - t_wall0, 2),
                    "corpus_split": safe_split_info,
                    "paired_bootstrap_vs_arm0": boot_rows,
                    "arms": clean_arm_summaries,
                }
                win_cfg["b15m_screen_summary"] = {
                    "winner_arm_id": int(winner["arm_id"]),
                    "winner_name": str(winner["name"]),
                    "paired_bootstrap_vs_arm0": boot_rows,
                }
                _atomic_write_json(os.path.join(args.out, "config.json"), win_cfg)
                _atomic_write_json(os.path.join(args.out, "b15m_screen_report.json"), screen_report)

                print(boot_out["markdown"], flush=True)
                print("==================== [B][15m] EQUAL-TOKENS / EQUAL-STEPS CURVE JSON ====================", flush=True)
                print(json.dumps({"winner": winner["name"], "curves": {r["name"]: r["token_curve"] for r in clean_arm_summaries}}), flush=True)
                print(
                    f"[done_b15m] winner=Arm {winner['arm_id']} ({winner['name']}) sel={winner['final_sel_bpb']:.5f} "
                    f"unseen={winner['final_unseen_bpb']:.5f} wall={time.perf_counter()-t_wall0:.1f}s",
                    flush=True,
                )
                _atomic_write_json(all_done_marker, {"ok": True, "winner": int(winner["arm_id"])})
                time.sleep(0.6)
            else:
                t_w0 = time.perf_counter()
                while not os.path.isfile(all_done_marker):
                    if (time.perf_counter() - t_w0) > 165.0:
                        break
                    time.sleep(0.2)
        else:
            if use_ddp:
                dist.barrier()
            if global_rank_env == 0:
                strip_keys = (
                    "unseen_doc_bits",
                    "unseen_doc_bytes",
                    "pre_unseen_doc_bits",
                    "pre_unseen_doc_bytes",
                    "ckpt_dir",
                    "ens_lps",
                )
                if ensemble_ddp_mode:
                    cal_ens = BA.calibrate_ensemble_weights_fast(
                        [r["ens_lps"] for r in local_results],
                        eval_groups,
                        min_gain=args.swa_cal_min_gain,
                    )
                    ens_w = list(cal_ens["weights"])
                    ens_seen = cal_ens["seen"]
                    ens_unseen = cal_ens["unseen"]
                    ens_sel = cal_ens["sel"]
                    cal_meta = {
                        "weights": [round(float(w), 6) for w in ens_w],
                        "cal_applied": bool(cal_ens["cal_applied"]),
                        "unif_sel_bpb": float(cal_ens["unif_sel_bpb"]),
                        "sel_bpb": round(float(ens_sel["bpb"]), 6),
                        "unif_unseen_bpb": float(cal_ens["unif_unseen_bpb"]),
                    }

                    best_single_idx = min(
                        range(len(local_results)),
                        key=lambda i: float(local_results[i]["final_sel_bpb"]),
                    )
                    best_single = local_results[best_single_idx]
                    boot_vs_best = BA._paired_bootstrap_delta(
                        ens_unseen["doc_bits"],
                        ens_unseen["doc_bytes"],
                        np.asarray(best_single["unseen_doc_bits"], dtype=np.float64),
                        np.asarray(best_single["unseen_doc_bytes"], dtype=np.int64),
                        n_boot=2000,
                        seed=20260423,
                    )

                    member_dirs = [f"member_{int(r['arm_id'])}" for r in local_results]
                    ens_meta = {
                        "member_dirs": member_dirs,
                        "weights": [round(float(w), 6) for w in ens_w],
                        "temps": [1.0] * len(local_results),
                        "seq_len": int(T_final),
                        "calibration": cal_meta,
                    }
                    _atomic_write_json(os.path.join(args.out, "ensemble.json"), ens_meta)

                    clean_members = [
                        {k: v for k, v in r.items() if k not in strip_keys}
                        for r in local_results
                    ]
                    ens_summary = {
                        "mode": "ensemble",
                        "n_members": len(local_results),
                        "weights": ens_meta["weights"],
                        "calibration": cal_meta,
                        "final_seen_bpb": round(float(ens_seen["bpb"]), 6),
                        "final_unseen_bpb": round(float(ens_unseen["bpb"]), 6),
                        "final_gap_bpb": round(float(ens_unseen["bpb"] - ens_seen["bpb"]), 6),
                        "final_sel_bpb": round(float(ens_sel["bpb"]), 6),
                        "best_single_member_id": int(best_single["arm_id"]),
                        "best_single_unseen_bpb": float(best_single["final_unseen_bpb"]),
                        "ens_vs_best_single_unseen_boot": boot_vs_best,
                        "members": clean_members,
                        "setup_s": round(t_setup_done, 2),
                        "total_wall_s": round(time.perf_counter() - t_wall0, 2),
                    }
                    _atomic_write_json(os.path.join(args.out, "run_summary.json"), ens_summary)
                    print("==================== [B] ENSEMBLE SUMMARY JSON ====================", flush=True)
                    print(json.dumps({k: v for k, v in ens_summary.items() if k != "members"}), flush=True)
                    for cm in clean_members:
                        print(json.dumps({"member": cm["name"], "swa": cm["swa"], "curve": cm["token_curve"]}), flush=True)
                    print(
                        f"[done_ensemble] K={len(local_results)} weights={ens_meta['weights']} "
                        f"seen={ens_summary['final_seen_bpb']:.5f} unseen={ens_summary['final_unseen_bpb']:.5f} "
                        f"gap={ens_summary['final_gap_bpb']:+.5f} sel={ens_summary['final_sel_bpb']:.5f} "
                        f"vs_best_single={boot_vs_best['delta']:+.5f} "
                        f"[{boot_vs_best['ci_lo']:+.5f},{boot_vs_best['ci_hi']:+.5f}] "
                        f"wall={time.perf_counter()-t_wall0:.1f}s",
                        flush=True,
                    )
                else:
                    r0 = local_results[0]
                    clean_r0 = {k: v for k, v in r0.items() if k not in strip_keys}
                    clean_r0["setup_s"] = round(t_setup_done, 2)
                    clean_r0["total_wall_s"] = round(time.perf_counter() - t_wall0, 2)
                    _atomic_write_json(os.path.join(args.out, "run_summary.json"), clean_r0)
                    print("==================== [B] EQUAL-TOKENS / EQUAL-STEPS CURVE JSON ====================", flush=True)
                    print(json.dumps({"name": clean_r0["name"], "swa": clean_r0["swa"], "curve": clean_r0["token_curve"]}), flush=True)
                    print(
                        f"[done_single] steps={r0['steps']} toks={r0['total_tokens']/1e9:.3f}B({r0['passes']:.2f}x) "
                        f"seen={r0['final_seen_bpb']:.5f} unseen={r0['final_unseen_bpb']:.5f} "
                        f"gap={r0['final_gap_bpb']:+.5f} swa_win={r0['swa'].get('winner')} "
                        f"wall={time.perf_counter()-t_wall0:.1f}s",
                        flush=True,
                    )
    finally:
        if active_loader_ref[0] is not None:
            try:
                active_loader_ref[0].stop()
            except Exception:
                pass
        if live_extra_ref[0] is not None:
            try:
                live_extra_ref[0].close()
                live_extra_ref[0] = None
            except Exception:
                pass
        if live_meta_ref[0] is not None:
            try:
                live_meta_ref[0].close()
                live_meta_ref[0] = None
            except Exception:
                pass
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        DS.cleanup_setup_markers(args.out, tmp_dir, global_rank_env)
        if use_ddp if "use_ddp" in locals() else False:
            try:
                if dist.is_initialized():
                    dist.barrier()
                    dist.destroy_process_group()
            except Exception:
                pass
        if global_rank_env == 0 and tmp_dir and os.path.isdir(tmp_dir):
            try:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            except Exception:
                pass


if __name__ == "__main__":
    _run_main()
