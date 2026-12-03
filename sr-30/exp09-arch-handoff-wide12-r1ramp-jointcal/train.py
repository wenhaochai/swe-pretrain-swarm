"""Speedrun Training Entry Point for 1-Pass Unlooped Wide-12L x 1536D x 4608I Inkling 2 Mini (`sr-30/exp08`, `[B][2.4h]`).

Pure-static parametric causal language model trained strictly from scratch on `--data` (including `--data/extra`
when present, `0` test-time adaptation, `0` external models/weights, `0` dev access):
  - `12L x 1536D x 4608I` (`24Q/4KV/hd=64`) 1-pass unlooped `Inkling 2 Mini` trunk (`loop_num_passes=1`,
    `fourier_rel_near=64, fourier_rel_freqs=32` DCT-II Split-Band FA3, `full_attn_every=6, full_attn_offset=5`
    Macro-Aligned Full-32K `[5, 11]`, `n_layers_per_attn_res_block=6, ar_reset_boundary=False` Cross-Stage `BlockAttnRes`,
    `emb_sqrtD=True`, `use_pack_gemm=True` WGMMA + paired `sconv` packing, `0` dead `MessageGate` params).
  - Combines `3/3`-seed verified unseen-repo `<tool_args>` BPB ablations (`Wave-4` + `Wave-5`) on top of Group A+B SOTA:
      1. `x0_mlp_gates` scalar-per-visit (`0.08` init, `3.0x` Adam LR) pre-MLP normalized token-identity residual skip +
         `lexmix_mode="none"` (`V0_w3_noW1`: `-0.10819` BPB vs `W0_ctrl`, `3/3` seeds) + Cross-Stage `ar_reset_boundary=False`
         (`V1_noreset_macro`: `-0.05693` BPB vs `V0`, `3/3` seeds) + `HoloDual` `<eos>`-isolated 4-rate `(0.0, 0.50, 0.85, 0.96)`
         causal EMA at Layer 0 (`V3_holo_noreset_mac`: `-0.00775` BPB vs `V1`, `6/6` paired wins across schedules).
      2. Linear `78%` WSD LR decay (`wsd_decay_frac=0.78`, `wsd_stable_end=0.22`, `lr=0.00993, adam_lr=0.00397, min_lr_ratio=0.015`),
         paired with analytical WSD LR-integral `FBall-Head(0.85)` + `RowEq-AdamH(0.15)` and `0.95 -> 0.85` momentum cooldown.
      3. `SqrtRepoBal` (`repo_alpha=0.50`) `ArgsOnly-LSE0` `head_bias` + `<tool_args>`-only-grad 1D Adam update
         (`args_grad_hb_lr=0.015`, anchored `L2` shrinkage + `logsumexp=0` gauge) + in-kernel `eps_nonargs=0.08` (`z_loss=0.0`).
      4. Full-corpus BPE fit (`sys_macro_strip_bpe=0`, `sys_macro_k=8` at encode time) + rank-sharded `StageLoader`
         (`order[rank::world]`) + Byte-Proportional Stage-1/2 & Stage-3 `prop15` `ArgDense` (`argdense_k_s3=3, prop_alpha_s3=0.15`,
         `V5_s3_prop15`: `-0.00620` BPB vs `V1`, `3/3` seeds) + `res0_rel=0.12`.
      5. Profile-conditioned `OpenHandsBashNorm` + AntiLoop (`k=3`) unlocking genuine-`<think>` `res==1` `extra/`
         subsets (`p_t0=0.22, p_t1=0.18`), epoch-gated and annealed `[0.58, 0.77]` strictly before `clean_cd_start=0.78`.
      6. Re-origined post-`0.78` `PEMA` + post-`0.82` `Sphere-SWA` Split-A OOS tournament + 4-channel `DualSurface` fold +
         2-fold repo-disjoint CV `MAP2D (inv_tau, delta_alpha)` static calibration inside `clock`.
"""
from __future__ import annotations

import os
import time

# Anchor wall-clock timer at module import line 1 (`RECENT_FAILURES` N5)
_T0_IMPORT = time.perf_counter()

# Forced (`=`, never `setdefault`) per-rank writable JIT/temp dirs BEFORE `import tempfile, torch` (`RECENT_FAILURES` N4)
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_base = "/tmp"
for _cand_tmp in ("/tmp", "/var/tmp", "/dev/shm"):
    if os.path.isdir(_cand_tmp) and os.access(_cand_tmp, os.W_OK):
        _jit_base = _cand_tmp
        break
_jit_root = os.path.join(_jit_base, f"nanotb_jit_{os.getpid()}_r{_local_rank_env}")
_jit_tmp = os.path.join(_jit_root, "tmp")
_jit_triton = os.path.join(_jit_root, "triton")
_jit_inductor = os.path.join(_jit_root, "inductor")
_jit_ext = os.path.join(_jit_root, "torch_ext")
for _d in (_jit_tmp, _jit_triton, _jit_inductor, _jit_ext):
    os.makedirs(_d, exist_ok=True)
os.environ["TMPDIR"] = _jit_tmp
os.environ["TRITON_CACHE_DIR"] = _jit_triton
os.environ["TORCHINDUCTOR_CACHE_DIR"] = _jit_inductor
os.environ["TORCH_EXTENSIONS_DIR"] = _jit_ext
if not os.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import argparse
import collections
import gc
import glob
import json
import math
import shutil
import subprocess
import sys
import tempfile
import traceback

tempfile.tempdir = _jit_tmp

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
for _np in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(_HERE))):
    if _np and os.path.isdir(os.path.join(_np, "nanotb")) and _np not in sys.path:
        sys.path.append(_np)

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

import cuda_kernels as CK
import data_pipeline as DP
import extra_stream as ES
import lexical as LEX
import model as M
import optim_zero1 as OZ

# Exported at module top-level for `extra_stream.py` (`import train as TMOD; TMOD.ToolArgsTokenTagger(ctok)`).
ToolArgsTokenTagger = DP.ToolArgsTokenTagger


class _FallbackClock:
    """Fallback wall-clock timer when `nanotb.clock` is not installed in unit tests."""

    def __init__(self, budget_s: float = 8400.0):
        self.budget_s = float(budget_s)
        self._acc = 0.0
        self._t0 = None

    def start(self):
        if self._t0 is None:
            self._t0 = time.perf_counter()

    def stop(self) -> bool:
        if self._t0 is not None:
            self._acc += time.perf_counter() - self._t0
            self._t0 = None
        return self._acc < self.budget_s

    def total(self) -> float:
        cur = self._acc
        if self._t0 is not None:
            cur += time.perf_counter() - self._t0
        return cur


def _make_clock(budget_s: float):
    try:
        from nanotb import clock as nt_clock
        return nt_clock
    except Exception:
        return _FallbackClock(budget_s)


# ==============================================================================
# Standalone Training-Only `TF-MTP-{2,3}` Head (Discarded After Training)
# ==============================================================================
class DetachedMTPHead(nn.Module):
    """Lightweight 2-offset (`d=2, 3`) teacher-forced lookahead adapters using detached `lm_head`."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.hidden = int(hidden)
        self.eps = float(eps)
        self.norm2 = nn.Parameter(torch.ones(self.hidden))
        self.proj2 = nn.Linear(self.hidden * 2, self.hidden, bias=False)
        self.norm3 = nn.Parameter(torch.ones(self.hidden))
        self.proj3 = nn.Linear(self.hidden * 2, self.hidden, bias=False)
        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self, seed: int = 1337):
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        for p_lin in (self.proj2, self.proj3):
            t = torch.empty(p_lin.weight.shape, dtype=torch.float32, device="cpu")
            nn.init.trunc_normal_(t, 0.0, 1.0, -3.0, 3.0, generator=g)
            p_lin.weight.copy_((t / math.sqrt(p_lin.weight.shape[1])).to(p_lin.weight.device))
        self.norm2.fill_(1.0)
        self.norm3.fill_(1.0)

    def project_offset(self, h_cur: torch.Tensor, emb_look: torch.Tensor, offset: int) -> torch.Tensor:
        cat_in = torch.cat([h_cur, emb_look.to(h_cur.dtype)], dim=-1)
        lin = self.proj2 if offset == 2 else self.proj3
        nw = self.norm2 if offset == 2 else self.norm3
        raw = F.linear(cat_in, lin.weight.to(cat_in.dtype))
        normed = F.rms_norm(raw.float(), (self.hidden,), weight=nw.float(), eps=self.eps)
        return (h_cur.float() + 0.5 * normed).to(h_cur.dtype)


def _exact_pytorch_weighted_ce(
    h: torch.Tensor,
    W: torch.Tensor,
    tgt: torch.Tensor,
    w: torch.Tensor,
    a_mask: torch.Tensor,
    w_denom: torch.Tensor,
    conj_tgt: torch.Tensor | None = None,
    beta_conj: float = 0.0,
    z_loss: float = 0.0,
    head_bias: torch.Tensor | None = None,
    eps_nonargs: float = 0.0,
    compute_hb_grad: bool = False,
    chunk: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Exact chunked FP32 CE + HomoConj + `eps_nonargs` + Z-loss + `<tool_args>`-only `hb_grad` fallback."""
    N = h.shape[0]
    V = W.shape[0]
    inv_w = 1.0 / w_denom.clamp(min=1.0)
    hb_f = head_bias.float() if head_bias is not None else None
    total_loss = torch.zeros((), dtype=torch.float32, device=h.device)
    arg_nll = torch.zeros((), dtype=torch.float32, device=h.device)
    hb_grad = torch.zeros(V, dtype=torch.float32, device=h.device) if compute_hb_grad else None

    for i in range(0, N, chunk):
        j = min(N, i + chunk)
        logits = F.linear(h[i:j].float(), W.float())
        if hb_f is not None:
            logits = logits + hb_f
        lse = torch.logsumexp(logits, dim=-1)
        t_c = tgt[i:j]
        a_c = a_mask[i:j]
        z_t = logits.gather(1, t_c.unsqueeze(1)).squeeze(1)
        nll = lse - z_t
        arg_nll = arg_nll + (nll.detach() * a_c).sum()

        if hb_grad is not None and float(a_c.sum().item()) > 0.0:
            with torch.no_grad():
                p_det = torch.exp(logits.detach() - lse.detach().unsqueeze(-1))
                p_det.scatter_add_(1, t_c.unsqueeze(1), torch.full((j - i, 1), -1.0, device=h.device, dtype=torch.float32))
                hb_grad.add_(torch.matmul(a_c.float(), p_det))

        if conj_tgt is not None and beta_conj > 0.0:
            c_c = conj_tgt[i:j]
            has_c = (c_c >= 0) & (c_c < V) & (c_c != t_c)
            safe_c = torch.where(has_c, c_c.clamp(min=0, max=V - 1), t_c)
            z_c = logits.gather(1, safe_c.unsqueeze(1)).squeeze(1)
            nll_c = lse - z_c
            b_eff = torch.where(has_c, torch.full_like(nll, float(beta_conj)), torch.zeros_like(nll))
            tok_loss = (1.0 - b_eff) * nll + b_eff * nll_c
        else:
            tok_loss = nll

        if eps_nonargs > 0.0:
            eps_r = torch.where(a_c > 0.0, torch.zeros_like(nll), torch.full_like(nll, float(eps_nonargs)))
            nll_uni = lse - logits.mean(dim=-1)
            tok_loss = (1.0 - eps_r) * tok_loss + eps_r * nll_uni

        if z_loss > 0.0:
            tok_loss = tok_loss + float(z_loss) * (lse * lse)
        total_loss = total_loss + (tok_loss * w[i:j]).sum() * inv_w
    return total_loss, arg_nll, a_mask.sum().detach(), hb_grad


# ==============================================================================
# Schedules & `SqrtRepoBal` `ArgsOnly-LSE0` `<tool_args>` Log-Marginal Prior
# ==============================================================================
def parse_stages(spec: str) -> list[tuple[int, int, float]]:
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        t_s, b_s, f_s = part.split(":")
        out.append((int(t_s), int(b_s), float(f_s)))
    assert len(out) >= 1, f"Invalid --stages spec: {spec}"
    out[-1] = (out[-1][0], out[-1][1], 1.0)
    return out


def wsd_lr_integral_progress(t_frac: float, wsd_decay_start: float, min_lr_ratio: float) -> float:
    """Exact cumulative WSD step-size integral fraction in `[0, 1]` matching effective weight travel (`optim_zero1`)."""
    tf = min(1.0, max(0.0, float(t_frac)))
    s = min(0.99, max(0.0, float(wsd_decay_start)))
    m = float(min_lr_ratio)
    total_area = s + 0.5 * (1.0 + m) * (1.0 - s)
    if total_area <= 1e-9:
        return tf
    if tf <= s:
        area = tf
    else:
        u = min(1.0, max(0.0, (tf - s) / max(1e-6, 1.0 - s)))
        area = s + (tf - s) * (1.0 - 0.5 * (1.0 - m) * u)
    return min(1.0, max(0.0, area / total_area))


def compute_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    peak_adam_lr: float,
    warmup_steps: int,
    wsd_decay_start: float,
    min_lr_ratio: float,
    mom_cd_end: float,
    fball_final_scale: float,
    clean_cd_start: float = 0.78,
) -> tuple[float, float, float, float, float]:
    """8xH100-verified linear WSD (`nanotb/399, 415`): flat on `[0, wsd_decay_start]`, linear decay on `[wsd_decay_start, 1]`.

    Note: `optim_zero1.py` expects `mom_cd_frac` in `[0, 1]` (`0.0` -> `m = 0.95`, `1.0` -> `m = 0.85`).
    """
    w_mult = min(1.0, float(step) / float(max(1, warmup_steps)))
    if t_frac <= wsd_decay_start:
        d_mult = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - wsd_decay_start) / max(1e-6, 1.0 - wsd_decay_start)))
        d_mult = float(min_lr_ratio) + (1.0 - float(min_lr_ratio)) * (1.0 - cd_prog)

    af_start = max(0.0, min(0.95, float(clean_cd_start) - 0.10))
    if t_frac <= af_start:
        af_cur = 1.0
    else:
        af_prog = min(1.0, max(0.0, (t_frac - af_start) / max(1e-6, 1.0 - af_start)))
        af_cur = 1.0 + 0.25 * af_prog

    # Scale `cd_prog` by `(0.95 - mom_cd_end) / 0.10` so `mom_cd_end=0.85` gives full `0 -> 1` cooldown in `optim_zero1`
    mom_span = max(0.0, min(1.0, (0.95 - float(mom_cd_end)) / 0.10))
    mom_cd = cd_prog * mom_span
    fb_prog = wsd_lr_integral_progress(t_frac, wsd_decay_start, min_lr_ratio)
    head_scale = 1.0 - (1.0 - float(fball_final_scale)) * fb_prog
    lr_cur = float(peak_lr) * w_mult * d_mult
    adam_lr_cur = float(peak_adam_lr) * w_mult * d_mult
    return lr_cur, adam_lr_cur, af_cur, mom_cd, head_scale


def fit_args_only_lse0_prior(
    toks_mmap: np.ndarray,
    cats_mmap: np.ndarray,
    offs: np.ndarray,
    excl_set: set[int],
    vocab_size: int,
    repo_ids: np.ndarray | None = None,
    repo_alpha: float = 0.50,
    mpt_floor: float = 8.0,
    scale: float = 1.0,
    max_scan_docs: int = 28000,
    seed: int = 42,
) -> tuple[np.ndarray, dict]:
    """Compute `SqrtRepoBal` `ArgsOnly-LSE0` `<tool_args>` log-marginal prior on non-holdout training documents."""
    n_docs = len(offs)
    elig = [i for i in range(n_docs) if i not in excl_set and (int(offs[i, 1]) - int(offs[i, 0])) >= 16]
    if len(elig) > max_scan_docs:
        rng = np.random.default_rng(int(seed) + 31337)
        elig = sorted(rng.choice(elig, size=max_scan_docs, replace=False).tolist())

    repo_cnt = collections.Counter()
    if repo_ids is not None and len(repo_ids) >= n_docs and repo_alpha > 0.0:
        for d_idx in elig:
            repo_cnt[int(repo_ids[d_idx])] += 1

    arg_cnt = np.zeros(int(vocab_size), dtype=np.float64)
    raw_tok_tot = 0
    for d_idx in elig:
        lo, hi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
        c_seg = np.asarray(cats_mmap[lo:hi])
        m_a = (c_seg == 6) | (c_seg == 7) | (c_seg == 9) | (c_seg == 21)
        if m_a.any():
            t_seg = np.asarray(toks_mmap[lo:hi], dtype=np.int64)[m_a]
            valid = (t_seg >= 0) & (t_seg < vocab_size)
            if valid.any():
                tv = t_seg[valid]
                raw_tok_tot += int(len(tv))
                w_doc = 1.0
                if repo_cnt:
                    rc = max(1, repo_cnt[int(repo_ids[d_idx])])
                    if rc > 1:
                        w_doc = rc ** (-float(repo_alpha))
                arg_cnt += np.bincount(tv, minlength=vocab_size).astype(np.float64) * w_doc

    # Rescale repo-balanced counts to match total observed `<tool_args>` token count so `mpt_floor` stays calibrated
    sum_w = float(arg_cnt.sum())
    if sum_w > 0.0 and raw_tok_tot > 0:
        arg_cnt *= float(raw_tok_tot) / sum_w

    n_arg_tot = float(arg_cnt.sum())
    pseudo = max(float(mpt_floor), 0.08 * (n_arg_tot / max(1.0, float(vocab_size))))
    lp = np.log(arg_cnt + pseudo)
    m_lp = float(lp.max())
    lse = m_lp + math.log(float(np.exp(lp - m_lp).sum()))
    lp_norm = (lp - lse) * float(scale)
    stats = {
        "scanned_docs": int(len(elig)),
        "arg_tokens": int(raw_tok_tot),
        "repo_alpha": round(float(repo_alpha), 3),
        "pseudo": round(pseudo, 3),
        "min_bias": round(float(lp_norm.min()), 4),
        "max_bias": round(float(lp_norm.max()), 4),
    }
    return lp_norm.astype(np.float32), stats


def _atomic_write_json(path: str, obj: dict) -> None:
    tmp_p = f"{path}.tmp.{os.getpid()}"
    with open(tmp_p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp_p, path)


def _atomic_torch_save(path: str, state_dict: dict) -> None:
    tmp_p = f"{path}.tmp.{os.getpid()}"
    torch.save(state_dict, tmp_p)
    os.replace(tmp_p, path)


@torch.no_grad()
def _capture_sharded_snapshot(opt: OZ.ShardedInklingMuonH, hb_cur: torch.Tensor | None) -> dict:
    """Zero-HBM RAM snapshot of ZeRO-1 shards + replicated leaves for mid-run spike rollback (`RECENT_FAILURES` N6)."""
    return {
        "muon_sh": [b["w_sh"].detach().cpu().clone() for b in opt.buckets],
        "head_sh": opt.head_sh.detach().cpu().clone(),
        "rep": [p.data.detach().float().cpu().clone() for p in opt.replicated_params],
        "hb": hb_cur.detach().float().cpu().clone() if hb_cur is not None else None,
    }


@torch.no_grad()
def _restore_sharded_snapshot(
    opt: OZ.ShardedInklingMuonH,
    model: M.Inkling2Mini,
    snap: dict,
) -> None:
    """Restore all ranks simultaneously from RAM snapshot and zero volatile momentum buffers after a loss spike."""
    dev = opt.dev
    for b, sh_cpu in zip(opt.buckets, snap["muon_sh"]):
        b["w_sh"].copy_(sh_cpu.to(device=dev, dtype=torch.float32))
        b["m1_sh"].zero_()
        w_act_sh = b["w_sh"].to(b["act_dt"]).contiguous()
        if opt.is_nccl:
            dist.all_gather_into_tensor(b["ag_act"], w_act_sh)
        elif opt.dist_on:
            dist.all_gather(list(b["ag_act"].chunk(opt.ws, dim=0)), w_act_sh)
        else:
            b["ag_act"].copy_(w_act_sh)
        ag = b["ag_act"]
        for p, i in zip(b["direct_plist"], b["direct_idx"]):
            p.data.copy_(ag[i])
        for p, i in zip(b["trans_plist"], b["trans_idx"]):
            p.data.copy_(ag[i].t())

    opt.head_sh.copy_(snap["head_sh"].to(device=dev, dtype=torch.float32))
    opt.head_m_sh.zero_()
    h_act_sh = opt.head_sh.to(opt.act_dtype).contiguous()
    if opt.is_nccl:
        dist.all_gather_into_tensor(opt.head_act_pad, h_act_sh)
    elif opt.dist_on:
        dist.all_gather(list(opt.head_act_pad.chunk(opt.ws, dim=0)), h_act_sh)
    else:
        opt.head_act_pad.copy_(h_act_sh)
    opt.head.data.copy_(opt.head_act)
    if opt.head_surface_rows is not None:
        LEX.fold_surface_rows_(opt.head_act, opt.head_surface_rows)

    for p, r_cpu in zip(opt.replicated_params, snap["rep"]):
        p.data.copy_(r_cpu.to(device=dev, dtype=p.dtype))
    for st_p in opt.adam.state.values():
        if "exp_avg" in st_p:
            st_p["exp_avg"].zero_()

    if snap.get("hb") is not None and model.use_head_bias and model.head_bias is not None:
        model.head_bias.data.copy_(snap["hb"].to(device=dev, dtype=torch.float32))


# ==============================================================================
# Argument Parser & Main Distributed Training Entry Point
# ==============================================================================
def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="1-Pass Wide-12L Inkling 2 Mini + Group B Speedrun Trainer (`[B][2.4h]`)")
    ap.add_argument("--data", type=str, required=True, help="Training corpus directory")
    ap.add_argument("--out", type=str, required=True, help="Output checkpoint directory")
    ap.add_argument("--tokenizer", type=str, default="/data/tokenizer/tokenizer.json")
    ap.add_argument("--seed", type=int, default=42)

    # Trunk architecture (`Wide-12L x 1536D x 4608I` `24Q/4KV/hd=64` 1-pass Inkling 2 Mini + Wave-4/5 3-seed winners)
    ap.add_argument("--vocab_size", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1536)
    ap.add_argument("--inter", type=int, default=4608)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--fourier_rel_near", type=int, default=64)
    ap.add_argument("--fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--full_attn_every", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=5)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=6)
    ap.add_argument("--ar_reset_boundary", type=int, default=0)
    ap.add_argument("--loop_start", type=int, default=0)
    ap.add_argument("--loop_end", type=int, default=12)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--ckpt_above_nloc", type=int, default=32768)

    # Single-factor verified winners & toggles
    ap.add_argument("--emb_sqrtD", type=int, default=1)
    ap.add_argument("--use_holo_dual", type=int, default=1)
    ap.add_argument("--use_x0_mlp", type=int, default=1)
    ap.add_argument("--x0_mlp_init", type=float, default=0.08)
    ap.add_argument("--x0_gate_lr_mult", type=float, default=3.0)
    ap.add_argument("--holo_gate_lr_mult", type=float, default=2.0)
    ap.add_argument("--use_pack_gemm", type=int, default=1)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--use_subscale", type=int, default=1)
    ap.add_argument("--attn_out_scale_init", type=float, default=2.0)
    ap.add_argument("--mlp_out_scale_init", type=float, default=0.5)
    ap.add_argument("--use_head_bias", type=int, default=1)
    ap.add_argument("--use_id_inv_tau", type=int, default=1)
    ap.add_argument("--head_bias_mpt", type=float, default=8.0)
    ap.add_argument("--head_bias_scale", type=float, default=1.0)
    ap.add_argument("--args_grad_hb_lr", type=float, default=0.015)
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--lexmix_mode", type=str, default="none")
    ap.add_argument("--blex_every", type=int, default=6)
    ap.add_argument("--lexmix_gate_bias", type=float, default=-4.0)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--preflight_smoke", type=int, default=0)

    # Optimizer, linear `78%` WSD schedule (`wsd_decay_frac=0.78` -> `wsd_stable_end=0.22`) & objective
    ap.add_argument("--stages", type=str, default="16384:16:0.14,32768:8:0.78,32768:8:1.00")
    ap.add_argument("--target_train_wall", type=float, default=8360.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--lr", type=float, default=0.00993)
    ap.add_argument("--adam_lr", type=float, default=0.00397)
    ap.add_argument("--min_lr_ratio", type=float, default=0.015)
    ap.add_argument("--wsd_decay_frac", type=float, default=0.78)
    ap.add_argument("--clean_cd_start", type=float, default=0.78)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--wd_emb", type=float, default=0.04)
    ap.add_argument("--head_row_eq", type=float, default=0.15)
    ap.add_argument("--fball_head_final_scale", type=float, default=0.85)
    ap.add_argument("--mom_cd_end", type=float, default=0.85)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--z_loss", type=float, default=0.0)
    ap.add_argument("--eps_nonargs", type=float, default=0.08)
    ap.add_argument("--beta_conj", type=float, default=0.02)
    ap.add_argument("--mtp_weight", type=float, default=0.08)

    # Group B data selection, `prop15` ArgDense (`V5_s3_prop15` in S1/2 + S3), `OpenHandsBashNorm` Extra & `MAP2D`
    ap.add_argument("--sys_macro_k", type=int, default=8)
    ap.add_argument("--sys_macro_strip_bpe", type=int, default=0)
    ap.add_argument("--bpe_fit_docs", type=int, default=2800)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--tok_workers", type=int, default=0)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--prefix_ramp_end", type=int, default=2048)
    ap.add_argument("--prefix_ramp_min", type=float, default=0.35)
    ap.add_argument("--argdense_k", type=int, default=3)
    ap.add_argument("--prop_alpha", type=float, default=0.15)
    ap.add_argument("--p_eof_s12", type=float, default=0.10)
    ap.add_argument("--argdense_k_s3", type=int, default=3)
    ap.add_argument("--prop_alpha_s3", type=float, default=0.15)
    ap.add_argument("--p_eof_s3", type=float, default=0.25)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.12)
    ap.add_argument("--q_r1_unsolved", type=float, default=0.65)
    ap.add_argument("--dup_rel", type=float, default=0.25)

    ap.add_argument("--use_extra", type=int, default=1)
    ap.add_argument("--extra_start", type=float, default=0.14)
    ap.add_argument("--extra_p_t0", type=float, default=0.22)
    ap.add_argument("--extra_p_t1", type=float, default=0.18)
    ap.add_argument("--extra_anneal_start", type=float, default=0.58)
    ap.add_argument("--extra_anneal_end", type=float, default=0.77)
    ap.add_argument("--extra_workers", type=int, default=4)

    ap.add_argument("--val_a_docs", type=int, default=24)
    ap.add_argument("--val_b_docs", type=int, default=32)
    ap.add_argument("--swa_enable", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.82)
    ap.add_argument("--swa_every", type=int, default=6)
    ap.add_argument("--pema_enable", type=int, default=1)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_every", type=int, default=6)
    ap.add_argument("--pema_gamma", type=float, default=6.94)
    ap.add_argument("--temp_cal", type=int, default=1)
    ap.add_argument("--joint_cal", type=int, default=1)
    ap.add_argument("--cal_rcap", type=float, default=8.0)
    ap.add_argument("--final_eval_reserve_s", type=float, default=36.0)
    ap.add_argument("--log_every", type=int, default=25)
    ap.add_argument("--test_rank0_prior_err", type=int, default=0)
    return ap


def main(argv=None):
    t_wall0 = _T0_IMPORT
    args = build_arg_parser().parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    wsd_decay_frac = min(0.92, max(0.05, float(args.wsd_decay_frac)))
    wsd_stable_end = 1.0 - wsd_decay_frac
    clean_cd_start = min(0.95, max(wsd_stable_end, float(args.clean_cd_start)))

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_ddp = world > 1

    # Resolve `<data>/train` when `--data <root>` is passed (`RECENT_FAILURES` N3)
    if (
        os.path.isfile(os.path.join(args.data, "tokens.bin"))
        or os.path.isfile(os.path.join(args.data, "sessions.jsonl.gz"))
        or os.path.isfile(os.path.join(args.data, "sessions.jsonl"))
    ):
        train_dir = args.data
    else:
        cand_tr = os.path.join(args.data, "train")
        train_dir = cand_tr if os.path.isdir(cand_tr) else args.data

    tok_src_path = M.resolve_tokenizer_path(
        os.path.join(args.data, "tokenizer", "tokenizer.json"),
        os.path.join(args.data, "tokenizer.json"),
        os.path.join(os.path.dirname(os.path.abspath(train_dir)), "tokenizer", "tokenizer.json"),
        args.tokenizer,
    )

    shm_base = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else _jit_tmp
    run_uid = f"sr30_exp08_{os.getppid()}"
    shm_prefix = os.path.join(shm_base, run_uid)
    extra_shm_dir = f"{shm_prefix}_extra"
    custom_bpe_path = os.path.join(args.out, "custom_bpe.json")
    hold_repos_path = f"{shm_prefix}_hold_repos.json"
    ready_flag = os.path.join(args.out, "_setup_ready.json")

    loader = None
    extra_proc = None
    extra_pool = None
    meta_scanner = None

    def _stop_extra_proc():
        nonlocal extra_proc
        if extra_proc is not None:
            try:
                if extra_proc.poll() is None:
                    extra_proc.terminate()
                    extra_proc.wait(timeout=2.0)
            except Exception:
                try:
                    extra_proc.kill()
                except Exception:
                    pass
            extra_proc = None

    def _cleanup_shm():
        if rank == 0:
            for p_rm in glob.glob(f"{shm_prefix}*"):
                try:
                    if os.path.isdir(p_rm):
                        shutil.rmtree(p_rm, ignore_errors=True)
                    else:
                        os.remove(p_rm)
                except OSError:
                    pass
            if os.path.exists(ready_flag):
                try:
                    os.remove(ready_flag)
                except OSError:
                    pass

    try:
        clock = _make_clock(args.target_train_wall)

        # ======================================================================
        # 1. Pre-CUDA Clocked Corpus Prep on Rank 0 (`0` CUDA-before-fork, `0` NCCL
        #    watchdog contention; Ranks 1..7 sleep at 0% CPU polling `_setup_ready.json`)
        # ======================================================================
        setup_pkg = None
        if rank == 0:
            if os.path.exists(ready_flag):
                try:
                    os.remove(ready_flag)
                except OSError:
                    pass
            clock.start()
            try:
                t_p0 = time.perf_counter()
                extra_root = os.path.join(train_dir, "extra")
                if not os.path.isdir(extra_root):
                    extra_root = os.path.join(args.data, "extra")
                has_extra_dir = bool(args.use_extra) and os.path.isdir(extra_root)
                src_toks, src_offs = DP.load_source_tokens(train_dir)
                dec = DP.SourceDecoder(tok_src_path) if (src_toks is not None and tok_src_path) else None

                macros = DP.discover_system_body_macros(
                    train_dir,
                    src_toks,
                    src_offs,
                    dec,
                    extra_dir=(extra_root if has_extra_dir else ""),
                    max_macros=int(args.sys_macro_k),
                    min_hits=4,
                    probe_docs=640,
                )
                ctok_r0, profile_samples = DP.fit_copy_tiktok(
                    train_dir,
                    int(args.vocab_size),
                    int(args.seed),
                    src_toks,
                    src_offs,
                    dec,
                    system_bodies=macros,
                    fit_docs=int(args.bpe_fit_docs),
                    return_samples=True,
                    strip_sys_bodies_in_bpe=bool(args.sys_macro_strip_bpe),
                )
                ctok_r0.save(custom_bpe_path)
                del src_toks, src_offs, dec

                meta_scanner = DP.AsyncMetadataScanner(train_dir, max_docs=int(args.max_docs))
                tok_main, cat_main, off_main, tok_dt, intrinsic_meta = DP.build_pretokenized_corpus(
                    train_dir,
                    custom_bpe_path,
                    ctok_r0,
                    shm_prefix=shm_prefix,
                    hf_tok_path=tok_src_path,
                    max_docs=int(args.max_docs),
                    num_workers=int(args.tok_workers),
                )
                offs_r0 = np.load(off_main)
                n_docs_tot = len(offs_r0)

                raw_m, meta_dt, meta_err = meta_scanner.try_join(max_wait_s=0.25, force_kill=False)
                meta_pending_r0 = (meta_err == "running")
                act_meta = DP.merge_meta(intrinsic_meta, raw_m)

                k_va = min(int(args.val_a_docs), max(1, n_docs_tot // 8)) if int(args.val_a_docs) > 0 else 0
                k_vb = min(int(args.val_b_docs), max(1, n_docs_tot // 8)) if int(args.val_b_docs) > 0 else 0
                if n_docs_tot < 16:
                    k_va = min(k_va, max(0, n_docs_tot // 4))
                    k_vb = min(k_vb, max(0, n_docs_tot // 4))

                val_a_docs, val_b_docs, excl_set, hold_repos = DP.split_repo_disjoint_holdouts(
                    offs_r0, act_meta, k_va, k_vb, int(args.seed), int(args.seq_len)
                )
                p_inc, repo_ids, sel_stats = DP.compute_r1safe_selection_plan(
                    offs_r0,
                    act_meta,
                    excl_set,
                    repo_alpha=float(args.repo_alpha),
                    res0_rel=float(args.res0_rel),
                    q_r1_unsolved=float(args.q_r1_unsolved),
                    dup_rel=float(args.dup_rel),
                )
                _atomic_write_json(hold_repos_path, sorted(hold_repos))

                extra_launched = False
                if has_extra_dir:
                    try:
                        os.makedirs(extra_shm_dir, exist_ok=True)
                        all_tr_repos = set()
                        res1_tr_repos = set()
                        rk_arr = act_meta.get("repo_keys") or []
                        rv_arr = act_meta.get("resolved")
                        for di, rk_s in enumerate(rk_arr):
                            if di in excl_set or not rk_s:
                                continue
                            all_tr_repos.add(rk_s)
                            if rv_arr is not None and int(rv_arr[di]) == 1:
                                res1_tr_repos.add(rk_s)
                        target_prof = ES.build_target_profile(
                            profile_samples, all_tr_repos, res1_tr_repos, hold_repos
                        )
                        target_prof_path = f"{shm_prefix}_target_profile.json"
                        _atomic_write_json(target_prof_path, target_prof)
                        env_ex = dict(os.environ)
                        env_ex["CUDA_VISIBLE_DEVICES"] = ""
                        env_ex["OMP_NUM_THREADS"] = "1"
                        cmd_ex = [
                            sys.executable,
                            os.path.join(_HERE, "extra_stream.py"),
                            "--tok_path",
                            custom_bpe_path,
                            "--out_dir",
                            extra_shm_dir,
                            "--auto_discover_dir",
                            extra_root,
                            "--target_profile_json",
                            target_prof_path,
                            "--parent_pid",
                            str(os.getpid()),
                            "--num_workers",
                            str(max(1, int(args.extra_workers))),
                            "--seed",
                            str(int(args.seed)),
                        ]
                        extra_proc = subprocess.Popen(
                            cmd_ex, env=env_ex, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                        )
                        extra_launched = True
                    except BaseException:
                        traceback.print_exc()
                        extra_launched = False

                go_prep = bool(clock.stop())
                setup_pkg = (
                    "ok",
                    shm_prefix,
                    tok_main,
                    cat_main,
                    off_main,
                    "uint16" if tok_dt == np.uint16 else "uint32",
                    val_a_docs,
                    val_b_docs,
                    sorted(excl_set),
                    p_inc,
                    repo_ids,
                    sel_stats,
                    meta_pending_r0,
                    extra_launched,
                    len(macros),
                    round(time.perf_counter() - t_p0, 2),
                    go_prep,
                )
                _atomic_write_json(ready_flag, {"status": "ok"})
            except BaseException as exc:
                traceback.print_exc()
                try:
                    clock.stop()
                except Exception:
                    pass
                setup_pkg = ("__ERR__", repr(exc))
                _atomic_write_json(ready_flag, {"status": "err", "error": repr(exc)})
        else:
            t_wait0 = time.perf_counter()
            while not os.path.isfile(ready_flag):
                if (time.perf_counter() - t_wait0) > 1800.0:
                    raise TimeoutError("Timed out waiting for rank-0 pre-CUDA corpus setup")
                time.sleep(0.05)

        has_cuda = torch.cuda.is_available() and os.environ.get("FORCE_CPU_DDP", "0") != "1"
        holo_triton_ok = True
        if has_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            backend = os.environ.get("DDP_BACKEND", "nccl")
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            assert M._HAS_TRITON and M._inkling_attn_fourier is not None, (
                "CUDA execution requires Triton Split-Band Fourier attention kernel (`RECENT_FAILURES` N2)"
            )
            if bool(args.use_holo_dual):
                holo_triton_ok = M._IHE.verify_holo_ema_parity(device)
        else:
            device = torch.device("cpu")
            backend = "gloo"
            if bool(args.use_holo_dual) and M._IHE._is_interpret():
                holo_triton_ok = M._IHE.verify_holo_ema_parity(device)

        if use_ddp and not dist.is_initialized():
            dist.init_process_group(backend=backend, rank=rank, world_size=world)

        torch.manual_seed(args.seed)
        np.random.seed(args.seed)

        if use_ddp:
            pkg_list = [setup_pkg]
            dist.broadcast_object_list(pkg_list, src=0)
            setup_pkg = pkg_list[0]
        if rank == 0 and os.path.exists(ready_flag):
            try:
                os.remove(ready_flag)
            except OSError:
                pass
        if setup_pkg[0] == "__ERR__":
            raise RuntimeError(f"Rank-0 corpus setup failed: {setup_pkg[1]}")

        (
            _,
            shm_prefix,
            tok_main,
            cat_main,
            off_main,
            tok_dt_str,
            val_a_docs,
            val_b_docs,
            excl_list,
            base_p_inc,
            base_repo_ids,
            sel_stats,
            meta_pending,
            extra_launched,
            n_macros,
            prep_dt,
            go_prep,
        ) = setup_pkg
        extra_shm_dir = f"{shm_prefix}_extra"
        train_excl_set = set(excl_list)

        ctok = M.CopyTikTok.load(custom_bpe_path)
        V = len(ctok.pb)
        tok_dt = np.uint16 if tok_dt_str == "uint16" else np.uint32
        base_offs = np.load(off_main)
        toks_mmap = np.memmap(tok_main, dtype=tok_dt, mode="r")
        cats_mmap = np.memmap(cat_main, dtype=np.uint8, mode="r")
        arg_blk_ps = DP.build_arg_block_prefix(cats_mmap, block=64)

        phi_train, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, V)
        canon_rep = np.asarray(canon_lut, dtype=np.int64)
        conj_gpu = torch.from_numpy(phi_train).to(device=device, dtype=torch.long)

        specials_all = list(ctok.special_tokens.values()) + list(getattr(ctok, "system_bodies", {}).values())
        surf_rows_gpu = (
            LEX.surface_rows(ctok.pb, canon_rep, specials=specials_all).to(device=device, dtype=torch.long)
            if bool(args.use_dual_surface)
            else None
        )

        if extra_launched:
            extra_pool = ES.ExtraShardPool(
                extra_shm_dir,
                rank=rank,
                world=world,
                bos_id=int(ctok.bos_id),
                eos_id=int(ctok.eos_id),
                seed=int(args.seed) + 500,
            )
            extra_pool.set_argdense_k(int(args.argdense_k))
            extra_pool.set_prop_alpha(float(args.prop_alpha))
            extra_pool.set_p_eof(float(args.p_eof_s12))
            extra_pool.set_prefix_ramp(
                int(args.ctx_warmup), int(args.prefix_ramp_end), float(args.prefix_ramp_min)
            )
            extra_pool.set_canon_rep(canon_rep)

        if rank == 0:
            print(
                f"[prep] docs={len(base_offs)} toks={len(toks_mmap):,} V={V} macros={n_macros} "
                f"val_a={len(val_a_docs)} val_b={len(val_b_docs)} extra={extra_launched} dt={prep_dt:.2f}s "
                f"wsd_stable_end={wsd_stable_end:.3f}(decay={wsd_decay_frac:.3f}) sel={sel_stats}",
                flush=True,
            )

        # ======================================================================
        # 2. Unclocked Model, Optimizer, Compile & Stage Peak-VRAM Preflight
        #    (Exact FP32 initial state restored BEFORE `clock.start()`!)
        # ======================================================================
        stages = parse_stages(args.stages)
        base_bt = float(stages[0][0] * stages[0][1])

        cfg = dict(
            M.CONFIG,
            vocab=V,
            layers=int(args.layers),
            hidden=int(args.hidden),
            inter=int(args.inter),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            d_rel=int(args.d_rel),
            rel_extent=int(args.rel_extent),
            fourier_rel_near=int(args.fourier_rel_near),
            fourier_rel_freqs=int(args.fourier_rel_freqs),
            sliding_window_size=int(args.sliding_window_size),
            full_attn_every=int(args.full_attn_every),
            full_attn_offset=int(args.full_attn_offset),
            n_layers_per_attn_res_block=int(args.n_layers_per_attn_res_block),
            ar_reset_boundary=bool(args.ar_reset_boundary),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.loop_num_passes),
            seq_len=int(args.seq_len),
            eos_id=int(ctok.eos_id),
            checkpoint_loop=True,
            split_checkpoint_loop=True,
            ckpt_above_nloc=int(args.ckpt_above_nloc),
            emb_sqrtD=bool(args.emb_sqrtD),
            use_holo_dual=bool(args.use_holo_dual),
            use_x0_mlp=bool(args.use_x0_mlp),
            x0_mlp_init=float(args.x0_mlp_init),
            use_pack_gemm=bool(args.use_pack_gemm),
            indep_head=bool(args.indep_head),
            use_subscale=bool(args.use_subscale),
            attn_out_scale_init=float(args.attn_out_scale_init),
            mlp_out_scale_init=float(args.mlp_out_scale_init),
            use_canon_d=bool(args.use_canon_d),
            lexmix_mode=str(args.lexmix_mode),
            blex_every=int(args.blex_every),
            lexmix_gate_bias=float(args.lexmix_gate_bias),
            use_head_bias=bool(args.use_head_bias),
            use_id_inv_tau=bool(args.use_id_inv_tau),
            use_dual_surface=bool(args.use_dual_surface),
            use_smear=bool(args.use_smear),
            emb_drop=0.0,
        )
        model = M.Inkling2Mini(cfg).to(device)
        if surf_rows_gpu is not None:
            model.set_surface_rows(surf_rows_gpu)
        model.init_weights(seed=int(args.seed))
        p_counts = model.param_counts()

        # Snapshot exact FP32 initial state BEFORE `ShardedInklingMuonH.__init__` casts 2D trunk leaves to BF16!
        init_sd_fp32 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        canon_swiglu_ok = False
        canon_swiglu_msg = "skipped"
        if bool(args.use_canon_d) and (device.type == "cuda" or bool(args.preflight_smoke)):
            ok_local, canon_swiglu_msg = M.verify_cuda_custom_ops(device)
            cs_t = torch.tensor([1 if ok_local else 0], dtype=torch.int32, device=device)
            if use_ddp:
                dist.all_reduce(cs_t, op=dist.ReduceOp.MIN)
            canon_swiglu_ok = bool(int(cs_t.item()) > 0) and (
                device.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1"
            )
            M.set_fused_canon_swiglu(canon_swiglu_ok)
        else:
            M.set_fused_canon_swiglu(False)

        if device.type == "cuda" and bool(args.compile):
            M.compile_blocks()
            OZ.compile_optim_kernels()

        opt = OZ.ShardedInklingMuonH(
            model,
            world_size=world,
            rank=rank,
            device=device,
            muon_lr=float(args.lr),
            adam_lr=float(args.adam_lr),
            max_grad_norm=float(args.grad_clip),
            mom_warm_steps=200,
            horizon_b2=bool(args.horizon_b2),
            emb_wd=float(args.wd_emb),
            head_surface_rows=surf_rows_gpu,
            head_row_eq=float(args.head_row_eq),
            x0_gate_lr_mult=float(args.x0_gate_lr_mult),
            holo_gate_lr_mult=float(args.holo_gate_lr_mult),
        )

        use_mtp = float(args.mtp_weight) > 0.0
        mtp_mod = DetachedMTPHead(int(args.hidden), eps=float(cfg["eps"])).to(device) if use_mtp else None
        if mtp_mod is not None:
            mtp_mod.reset_parameters(seed=int(args.seed) + 4242)
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            mtp_opt = torch.optim.AdamW(
                mtp_mod.parameters(), lr=float(args.adam_lr), betas=(0.9, 0.95), weight_decay=0.01
            )
        else:
            init_mtp_sd = None
            mtp_opt = None

        use_fused_ce = False
        ce_ws = None
        if device.type == "cuda":
            use_fused_ce = CK.select_verified_dense_ce(V, int(args.hidden), device, use_ddp=use_ddp)
            if use_fused_ce or V % 8 == 0:
                ce_ws = CK.DenseBF16CEWorkspace(
                    chunk=4096,
                    vocab=V,
                    hidden=int(args.hidden),
                    device=device,
                    world=world,
                    alloc_wgrad=True,
                    surf_rows=surf_rows_gpu,
                )

        # Unclocked compile & HBM preflight across unique `(bl, T)` stage shapes (`RECENT_FAILURES` N1: CPU-testable too)
        if (device.type == "cuda" and bool(args.compile)) or bool(args.preflight_smoke):
            try:
                opt.warmup_compiled_helpers()
            except Exception as _comp_e:
                if device.type == "cuda" and "Compiler" in repr(_comp_e):
                    if rank == 0:
                        print(f"[warn] Inductor unavailable ({_comp_e}); falling back to eager+Triton", flush=True)
                    M.uncompile_blocks()
                    OZ._MUON_ROW = OZ._muon_shard_step_row
                    OZ._MUON_COL = OZ._muon_shard_step_col
                    OZ._ADAMH_P1 = OZ._adamh_sharded_part1_impl
                    OZ._ADAMH_P2 = OZ._adamh_sharded_part2_impl
                    opt.warmup_compiled_helpers()
                else:
                    raise
            seen_shapes = []
            for st_T, st_B, _ in stages:
                st_bl = max(1, st_B // max(1, world))
                eff_T = st_T if device.type == "cuda" else min(64, max(16, st_T))
                if (st_bl, eff_T) not in seen_shapes:
                    seen_shapes.append((st_bl, eff_T))
            model.train()
            for w_bl, w_T in seen_shapes:
                for _attempt in range(2):
                    oom_local = 0
                    try:
                        opt.zero_grad()
                        if mtp_opt is not None:
                            mtp_opt.zero_grad(set_to_none=True)
                        wx = torch.randint(0, min(V, 256), (w_bl, w_T), device=device, dtype=torch.long)
                        wcu, wmx = M.doc_boundaries(wx, eos_id=int(ctok.eos_id))
                        wh = model.hidden(wx.reshape(-1), wcu, wmx)
                        wh_ce = wh.view(w_bl, w_T, -1)[:, :-1, :].reshape(-1, int(args.hidden)).contiguous()
                        wt = wx[:, 1:].reshape(-1).contiguous()
                        ww = torch.ones_like(wt, dtype=torch.float32)
                        wa = torch.zeros_like(wt, dtype=torch.float32)
                        wa[::4] = 1.0
                        wden = ww.sum()
                        if use_ddp:
                            dist.all_reduce(wden, op=dist.ReduceOp.AVG)
                        hw_list = []
                        a_out = [torch.zeros((), device=device), torch.zeros((), device=device)]
                        if ce_ws is not None:
                            wl = CK.FusedDenseBF16CE.apply(
                                wh_ce,
                                opt.head_act,
                                wt,
                                ww,
                                wa,
                                wden,
                                None,
                                1.0,
                                ce_ws,
                                opt.g_head_sh,
                                hw_list,
                                a_out,
                                None,
                                0.0,
                                True,
                                float(args.z_loss),
                                model.head_bias,
                                float(args.eps_nonargs),
                                bool(float(args.args_grad_hb_lr) > 0.0 and model.head_bias is not None),
                            )
                        else:
                            wl, _, _, _ = _exact_pytorch_weighted_ce(
                                wh_ce,
                                model.composed_head_weight(),
                                wt,
                                ww,
                                wa,
                                wden,
                                z_loss=float(args.z_loss),
                                head_bias=model.head_bias,
                                eps_nonargs=float(args.eps_nonargs),
                                compute_hb_grad=bool(float(args.args_grad_hb_lr) > 0.0 and model.head_bias is not None),
                            )
                        wl.backward()
                        opt.step(
                            0.0,
                            0.0,
                            head_grad_override=(ce_ws.gW_fp32_pad if ce_ws is not None else None),
                            fball_head_scale=1.0,
                            head_grad_ready=(ce_ws is not None),
                            head_works=hw_list,
                            mom_cd_frac=1.0,
                            batch_mult=1.0,
                        )
                        del wx, wcu, wh, wh_ce, wt, ww, wa, wl
                    except torch.cuda.OutOfMemoryError:
                        oom_local = 1
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    oom_t = torch.tensor([oom_local], device=device, dtype=torch.int32)
                    if use_ddp:
                        dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                    if int(oom_t.item()) == 0:
                        break
                    if _attempt == 0 and int(model.c.get("ckpt_above_nloc", 32768)) > 0:
                        if rank == 0:
                            print(
                                f"[warmup] OOM at ({w_bl}, {w_T}); falling back to ckpt_above_nloc=0 across all ranks",
                                flush=True,
                            )
                        model.c["ckpt_above_nloc"] = 0
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
                    else:
                        raise RuntimeError(f"Preflight CUDA OOM at shape ({w_bl}, {w_T}) even with ckpt_above_nloc=0")
            if device.type == "cuda":
                torch.cuda.synchronize()

            # Restore bit-exact FP32 parameters & buffers BEFORE `clock.start()`!
            with torch.no_grad():
                for pname, p in model.named_parameters():
                    p.data = init_sd_fp32[pname].to(device=device, dtype=torch.float32)
                for bname, buf in model.named_buffers():
                    if buf is not None and bname in init_sd_fp32:
                        buf.data.copy_(init_sd_fp32[bname].to(device=device, dtype=buf.dtype))
                if surf_rows_gpu is not None:
                    model.set_surface_rows(surf_rows_gpu)
                opt.reset_from_model()
                opt.zero_grad()
                if mtp_mod is not None and init_mtp_sd is not None:
                    mtp_mod.load_state_dict(init_mtp_sd)
                    mtp_opt = torch.optim.AdamW(
                        mtp_mod.parameters(), lr=float(args.adam_lr), betas=(0.9, 0.95), weight_decay=0.01
                    )
            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

        del init_sd_fp32
        if init_mtp_sd is not None:
            del init_mtp_sd

        if rank == 0:
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
            print(
                f"[model] Inkling2Mini {args.layers}Lx{args.hidden}Dx{args.inter}I (1-pass) "
                f"params={p_counts} fused_ce={use_fused_ce} holo_triton={holo_triton_ok} "
                f"canon_swiglu={canon_swiglu_ok}({canon_swiglu_msg}) preflight_vram={vram_gb:.2f}GiB",
                flush=True,
            )

        # ======================================================================
        # 3. Clocked 3-Stage Training Loop + `SqrtRepoBal` Prior + `ExtraShardPool`
        # ======================================================================
        resampler_box = [DP.GoldenEpochResampler(base_p_inc, base_repo_ids, train_excl_set, seed=int(args.seed) + 777)]
        epoch_cache: dict[int, np.ndarray] = {}
        pack_one_row, get_epoch_fn = DP.make_argdense_pack_fn(
            base_offs,
            arg_blk_ps,
            canon_rep,
            resampler_box,
            epoch_cache,
            ctx_warmup=int(args.ctx_warmup),
            argdense_k=int(args.argdense_k),
            p_eof_s12=float(args.p_eof_s12),
            argdense_k_s3=int(args.argdense_k_s3),
            p_eof_s3=float(args.p_eof_s3),
            prop_alpha=float(args.prop_alpha),
            prop_alpha_s3=float(args.prop_alpha_s3),
            prefix_ramp_end=int(args.prefix_ramp_end),
            prefix_ramp_min=float(args.prefix_ramp_min),
        )

        if "NANOTB_TRAIN_SECONDS" in os.environ:
            budget_s = min(float(args.target_train_wall), float(os.environ["NANOTB_TRAIN_SECONDS"]))
            _now_s = lambda: float(clock.total())
        else:
            budget_s = float(args.target_train_wall)
            _now_s = lambda: float(time.perf_counter() - t_wall0)

        t_frac_box = [0.0]
        extra_ep_gate_box = [1.0]
        elig_corpus_toks = max(1.0, float(len(toks_mmap)) * float(sel_stats.get("mean_p_inc", 0.78) or 0.78))

        def extra_prob_fn(_emitted: int) -> tuple[float, float]:
            tf = t_frac_box[0]
            s0 = float(args.extra_start)
            a0, a1 = float(args.extra_anneal_start), float(args.extra_anneal_end)
            if tf < s0 or tf >= a1 or not bool(args.use_extra):
                return 0.0, 0.0
            if tf <= a0:
                m_ex = 1.0
            else:
                m_ex = max(0.0, 1.0 - (tf - a0) / max(1e-6, a1 - a0))
            m_ex *= extra_ep_gate_box[0]
            return float(args.extra_p_t0) * m_ex, float(args.extra_p_t1) * m_ex

        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]
        cur_batch_mult = float(cur_T * cur_B) / base_bt
        is_last_stage = len(stages) == 1
        loader = DP.StageLoader(
            toks_mmap,
            cats_mmap,
            cur_T,
            cur_B,
            rank,
            world,
            int(args.seed) + 1000,
            int(ctok.eos_id),
            pack_one_row,
            get_epoch_fn,
            is_cooldown=is_last_stage,
            start_ep=0,
            start_frac=0.0,
            extra_pool=extra_pool,
            extra_prob_fn=extra_prob_fn,
            pin_memory=(device.type == "cuda"),
        )

        base_cat_w = torch.zeros(32, dtype=torch.float32, device=device)
        for ci, cw in enumerate(
            (
                0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42, 0.96,
                0.08, 0.06, 0.32, 0.24, 0.07, 0.05, 0.04, 0.13, 0.00, 0.08, 0.11, 0.15,
            )
        ):
            base_cat_w[ci] = float(cw)
        base_cat_w[31] = 0.0

        # Dedicated `<tool_args>`-only-grad 1D Adam state for `head_bias` (`256 KiB` total) + PEMA/SWA trackers
        use_hb_grad = bool(args.use_head_bias) and model.head_bias is not None and float(args.args_grad_hb_lr) > 0.0
        hb_prior_gpu: torch.Tensor | None = None
        hb_m = torch.zeros(V, dtype=torch.float32, device=device) if use_hb_grad else None
        hb_v = torch.zeros(V, dtype=torch.float32, device=device) if use_hb_grad else None
        hb_step_num = 0
        hb_pema: torch.Tensor | None = None
        hb_swa: torch.Tensor | None = None
        hb_final_bak: torch.Tensor | None = None

        # Mid-run spike rollback state (`RECENT_FAILURES` N6)
        safe_snap: dict | None = None
        ema_loss: float | None = None
        lr_spike_mult = 1.0
        spike_rollbacks = 0

        ctrl_t = torch.zeros(1, dtype=torch.float64, device=device)
        elapsed_s = _now_s() if rank == 0 else 0.0
        if use_ddp:
            if rank == 0:
                ctrl_t[0] = elapsed_s
            dist.broadcast(ctrl_t, src=0)
            elapsed_s = float(ctrl_t.item())

        loop_start_s = elapsed_s
        step_budget_s = max(loop_start_s + 2.0, budget_s - float(args.final_eval_reserve_s))
        step_span_s = max(1.0, step_budget_s - loop_start_s)

        last_sync_tot = elapsed_s
        last_sync_step = 0
        avg_dt = 0.56
        stage_start_s = elapsed_s
        stage_steps = 0
        step = 0
        total_tokens = 0
        finalized_in_clock = False
        go = bool(go_prep)
        prior_stats = {}
        stage_log = []
        tournament_info = {}
        temp_info = {}

        while go:
            step += 1
            stage_steps += 1
            total_tokens += cur_T * cur_B

            est_tot = elapsed_s + avg_dt
            if args.max_steps > 0:
                t_frac = min(1.0, float(step - 1) / float(max(1, args.max_steps)))
                extra_ep_gate_box[0] = 1.0
            else:
                t_frac = min(1.0, max(0.0, (elapsed_s - loop_start_s) / step_span_s))
                if step >= 16:
                    proj_tot_toks = (step_span_s / max(0.05, avg_dt)) * float(cur_T * cur_B)
                    e_proj = proj_tot_toks / elig_corpus_toks
                    extra_ep_gate_box[0] = min(1.0, max(0.0, (e_proj - 0.85) / (1.85 - 0.85)))
            t_frac_box[0] = t_frac

            batch = loader.next_batch()
            clock.start()

            # Step 1 inside `clock`: Fit `SqrtRepoBal` `ArgsOnly-LSE0` `<tool_args>` `head_bias` (`01:20 UTC` DDP-safe)
            if step == 1 and bool(args.use_head_bias) and model.head_bias is not None:
                hb_ok = torch.ones(1, dtype=torch.int32, device=device)
                if rank == 0:
                    try:
                        if bool(args.test_rank0_prior_err):
                            raise RuntimeError("Injected rank-0 prior failure test")
                        hb_np, prior_stats = fit_args_only_lse0_prior(
                            toks_mmap,
                            cats_mmap,
                            base_offs,
                            train_excl_set,
                            vocab_size=V,
                            repo_ids=base_repo_ids,
                            repo_alpha=float(args.repo_alpha),
                            mpt_floor=float(args.head_bias_mpt),
                            scale=float(args.head_bias_scale),
                            seed=int(args.seed),
                        )
                        model.head_bias.data.copy_(torch.from_numpy(hb_np).to(device=device, dtype=torch.float32))
                    except BaseException:
                        traceback.print_exc()
                        model.head_bias.data.zero_()
                        hb_ok[0] = 0
                if use_ddp:
                    dist.broadcast(hb_ok, src=0)
                    dist.broadcast(model.head_bias.data, src=0)
                hb_prior_gpu = model.head_bias.detach().float().clone()
                if rank == 0:
                    print(f"[head_bias] ok={int(hb_ok.item())} stats={prior_stats}", flush=True)

            lr_cur_base, adam_lr_cur_base, af_cur, mom_cd_cur, head_scale_cur = compute_wsd_schedule(
                step=step,
                t_frac=t_frac,
                peak_lr=float(args.lr),
                peak_adam_lr=float(args.adam_lr),
                warmup_steps=int(args.warmup_steps),
                wsd_decay_start=wsd_stable_end,
                min_lr_ratio=float(args.min_lr_ratio),
                mom_cd_end=float(args.mom_cd_end),
                fball_final_scale=float(args.fball_head_final_scale),
                clean_cd_start=clean_cd_start,
            )
            lr_cur = lr_cur_base * math.sqrt(max(1.0, cur_batch_mult)) * lr_spike_mult
            adam_lr_cur = adam_lr_cur_base * lr_spike_mult

            x_cpu, y_cpu, c_cpu, m_cpu, cu_cpu, max_seq = batch
            nb = device.type == "cuda"
            x_gpu = x_cpu.to(device=device, dtype=torch.long, non_blocking=nb)
            y_gpu = y_cpu.to(device=device, dtype=torch.long, non_blocking=nb)
            c_gpu = c_cpu.to(device=device, dtype=torch.long, non_blocking=nb)
            m_gpu = m_cpu.to(device=device, non_blocking=nb).to(torch.float32).mul_(1.0 / 255.0)
            cu_gpu = cu_cpu.to(device=device, dtype=torch.int32, non_blocking=nb)

            bl_cur, T_cur = x_gpu.shape
            model.train()
            opt.zero_grad()
            if mtp_opt is not None:
                mtp_opt.zero_grad(set_to_none=True)

            h_all = model.hidden(x_gpu.reshape(-1), cu_gpu, int(max_seq))
            h_3d = h_all.view(bl_cur, T_cur, -1)
            h_ce = h_3d[:, :-1, :].reshape(-1, int(args.hidden)).contiguous()

            tgt_flat = y_gpu.reshape(-1)
            cat_flat = c_gpu.reshape(-1)
            mult_flat = m_gpu.reshape(-1)

            cat_w_step = base_cat_w.clone()
            if af_cur > 1.0:
                inv_af = 1.0 / float(af_cur)
                for c_damp in (0, 1, 2, 3, 10, 11, 14, 15, 16, 17):
                    cat_w_step[c_damp] *= inv_af
            cat_w_step[31] = 0.0
            w_tot = cat_w_step[cat_flat.clamp(0, 31)] * mult_flat
            a_mask = ((cat_flat == 6) | (cat_flat == 7) | (cat_flat == 9) | (cat_flat == 21)).to(torch.float32)

            w_denom = w_tot.sum()
            w_work = dist.all_reduce(w_denom, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            beta_eff = (
                float(args.beta_conj) * max(0.0, 1.0 - t_frac / max(1e-6, clean_cd_start))
                if (conj_gpu is not None and t_frac < clean_cd_start)
                else 0.0
            )
            # Anneal `eps_nonargs` to `0.0` at `clean_cd_start=0.78` so Stage-3 cooldown is pure unsmoothed MLE
            eps_na_start = min(0.58, max(0.0, clean_cd_start - 0.15))
            eps_na_eff = (
                float(args.eps_nonargs)
                if t_frac <= eps_na_start
                else (
                    float(args.eps_nonargs)
                    * max(0.0, 1.0 - (t_frac - eps_na_start) / max(1e-6, clean_cd_start - eps_na_start))
                    if t_frac < clean_cd_start
                    else 0.0
                )
            )
            conj_tgt = conj_gpu[tgt_flat] if (conj_gpu is not None and beta_eff > 0.0) else None
            hb_arg = model.head_bias if (model.use_head_bias and model.head_bias is not None) else None

            # Optional detached-head `TF-MTP-{2,3}` (annealed cleanly to `0.0` at `clean_cd_start=0.78`)
            mtp_loss_total = None
            mtp_w_cur = 0.0
            if mtp_mod is not None and t_frac < clean_cd_start and T_cur >= 8:
                mtp_a0 = min(0.55, max(0.0, clean_cd_start - 0.18))
                if t_frac <= mtp_a0:
                    mtp_w_cur = float(args.mtp_weight)
                else:
                    mtp_w_cur = float(args.mtp_weight) * max(
                        0.0, 1.0 - (t_frac - mtp_a0) / max(1e-6, clean_cd_start - mtp_a0)
                    )
            if mtp_w_cur > 1e-6 and mtp_mod is not None:
                mtp_mod.train()
                not_eos = x_gpu != int(ctok.eos_id)
                emb_detached = model.embed_tokens(x_gpu.reshape(-1)).detach().view(bl_cur, T_cur, -1)
                W_mtp_det = opt.head_act.detach() if ce_ws is not None else model.composed_head_weight().detach()
                mtp_terms = []
                for d_off in (2, 3):
                    if T_cur <= d_off:
                        continue
                    valid_m = not_eos[:, :-d_off] & not_eos[:, 1:T_cur - d_off + 1]
                    if d_off == 3:
                        valid_m = valid_m & not_eos[:, 2:T_cur - 1]
                    c_d = c_gpu[:, d_off - 1:]
                    m_d = m_gpu[:, d_off - 1:]
                    w_d = (cat_w_step[c_d.clamp(0, 31)] * valid_m.to(torch.float32) * m_d).reshape(-1)
                    wd_sum = w_d.sum()
                    if use_ddp:
                        dist.all_reduce(wd_sum, op=dist.ReduceOp.AVG)
                    h_in_d = h_3d[:, :-d_off, :].reshape(-1, int(args.hidden))
                    e_lk_d = emb_detached[:, d_off - 1:-1, :].reshape(-1, int(args.hidden))
                    h_mtp = mtp_mod.project_offset(h_in_d, e_lk_d, offset=d_off)
                    tgt_d = x_gpu[:, d_off:].reshape(-1).contiguous()
                    z_mask_d = torch.zeros_like(w_d)
                    if ce_ws is not None:
                        l_d = CK.FusedDenseBF16CE.apply(
                            h_mtp,
                            W_mtp_det,
                            tgt_d,
                            w_d,
                            z_mask_d,
                            wd_sum,
                            None,
                            1.0,
                            ce_ws,
                            None,
                            None,
                            None,
                            None,
                            0.0,
                            False,
                            float(args.z_loss),
                            hb_arg,
                            0.0,
                            False,
                        )
                    else:
                        l_d, _, _, _ = _exact_pytorch_weighted_ce(
                            h_mtp, W_mtp_det, tgt_d, w_d, z_mask_d, wd_sum, z_loss=float(args.z_loss), head_bias=hb_arg
                        )
                    mtp_terms.append(l_d)
                if mtp_terms:
                    mtp_loss_total = (0.5 * mtp_w_cur) * sum(mtp_terms)

            head_works = []
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]
            hb_grad_step = None
            if ce_ws is not None:
                ce_loss = CK.FusedDenseBF16CE.apply(
                    h_ce,
                    opt.head_act,
                    tgt_flat,
                    w_tot,
                    a_mask,
                    w_denom,
                    w_work,
                    1.0,
                    ce_ws,
                    opt.g_head_sh,
                    head_works,
                    args_stats_out,
                    conj_tgt,
                    beta_eff,
                    True,
                    float(args.z_loss),
                    hb_arg,
                    eps_na_eff,
                    use_hb_grad,
                )
                if use_hb_grad:
                    hb_grad_step = ce_ws.hb_grad_fp32
            else:
                if w_work is not None:
                    w_work.wait()
                ce_loss, a_nll, a_cnt, hb_grad_cpu = _exact_pytorch_weighted_ce(
                    h_ce,
                    model.composed_head_weight(),
                    tgt_flat,
                    w_tot,
                    a_mask,
                    w_denom,
                    conj_tgt=conj_tgt,
                    beta_conj=beta_eff,
                    z_loss=float(args.z_loss),
                    head_bias=hb_arg,
                    eps_nonargs=eps_na_eff,
                    compute_hb_grad=use_hb_grad,
                )
                args_stats_out[0] = a_nll
                args_stats_out[1] = a_cnt
                hb_grad_step = hb_grad_cpu

            # Synchronized NaN / catastrophic loss-spike check BEFORE mutating weights (`RECENT_FAILURES` N6)
            loss_val_local = float(ce_loss.detach().item())
            bad_step_local = 1 if (
                (not math.isfinite(loss_val_local))
                or (ema_loss is not None and step > 40 and loss_val_local > max(2.6 * ema_loss + 1.2, ema_loss + 2.5))
            ) else 0
            bad_t = torch.tensor([bad_step_local], device=device, dtype=torch.int32)
            if use_ddp:
                dist.all_reduce(bad_t, op=dist.ReduceOp.MAX)

            if int(bad_t.item()) > 0 and safe_snap is not None and spike_rollbacks < 4:
                for hw_w in head_works:
                    hw_w.wait()
                head_works.clear()
                _restore_sharded_snapshot(opt, model, safe_snap)
                opt.zero_grad()
                if mtp_opt is not None:
                    mtp_opt.zero_grad(set_to_none=True)
                lr_spike_mult = max(0.35, lr_spike_mult * 0.72)
                spike_rollbacks += 1
                if rank == 0:
                    print(
                        f"[spike_guard] step={step} loss={loss_val_local:.4f} ema={ema_loss:.4f} -> "
                        f"restored snapshot & scaled lr_mult={lr_spike_mult:.3f} (rollbacks={spike_rollbacks})",
                        flush=True,
                    )
                st = {}
            else:
                if math.isfinite(loss_val_local):
                    ema_loss = loss_val_local if ema_loss is None else (0.97 * ema_loss + 0.03 * loss_val_local)

                tot_loss = (ce_loss + mtp_loss_total) if mtp_loss_total is not None else ce_loss
                tot_loss.backward()

                if mtp_loss_total is not None and mtp_opt is not None:
                    if use_ddp:
                        for mp_p in mtp_mod.parameters():
                            if mp_p.grad is not None:
                                dist.all_reduce(mp_p.grad, op=dist.ReduceOp.AVG)
                    torch.nn.utils.clip_grad_norm_(mtp_mod.parameters(), float(args.grad_clip))
                    for pg in mtp_opt.param_groups:
                        pg["lr"] = adam_lr_cur
                    mtp_opt.step()

                want_log_gn = bool(rank == 0 and (step == 1 or step % max(1, int(args.log_every)) == 0))
                st = opt.step(
                    lr_cur,
                    adam_lr_cur,
                    head_grad_override=(ce_ws.gW_fp32_pad if ce_ws is not None else None),
                    fball_head_scale=head_scale_cur,
                    head_grad_ready=(ce_ws is not None),
                    head_works=head_works,
                    mom_cd_frac=mom_cd_cur,
                    batch_mult=cur_batch_mult,
                    log_gnorms=want_log_gn,
                )

                # `<tool_args>`-Only-Grad 1D Adam update on `model.head_bias` anchored to `hb_prior_gpu`
                if use_hb_grad and hb_grad_step is not None and model.head_bias is not None:
                    with torch.no_grad():
                        hb_pack = torch.empty(V + 1, dtype=torch.float32, device=device)
                        hb_pack[:V].copy_(hb_grad_step)
                        hb_pack[V] = args_stats_out[1]
                        if use_ddp:
                            dist.all_reduce(hb_pack, op=dist.ReduceOp.SUM)
                        tot_acnt = float(hb_pack[V].item())
                        if tot_acnt >= 1.0:
                            hb_step_num += 1
                            g_hb = hb_pack[:V] / tot_acnt
                            gn_hb = g_hb.norm().clamp(min=1e-12)
                            g_hb.mul_(torch.clamp(float(args.grad_clip) / gn_hb, max=1.0))
                            hb_m.lerp_(g_hb, 0.10)
                            hb_v.lerp_(g_hb * g_hb, 0.02)
                            bc1_hb = 1.0 - (0.90 ** hb_step_num)
                            bc2_hb = 1.0 - (0.98 ** hb_step_num)
                            u_hb = (hb_m / bc1_hb) / ((hb_v / bc2_hb).sqrt() + 1e-8)
                            lr_hb = float(args.args_grad_hb_lr) * (adam_lr_cur / max(1e-8, float(args.adam_lr)))
                            if hb_prior_gpu is not None:
                                model.head_bias.data.sub_((lr_hb * 0.02) * (model.head_bias.data - hb_prior_gpu))
                            model.head_bias.data.sub_(lr_hb * u_hb)
                            model.head_bias.data.sub_(torch.logsumexp(model.head_bias.data, dim=0))

                if step == 20 or (step % 250 == 0):
                    safe_snap = _capture_sharded_snapshot(opt, model.head_bias)

            # Re-origined Post-`0.78` Spherical Power-EMA & Sphere-SWA strictly after extra stream has annealed!
            if bool(args.pema_enable) and (
                (t_frac >= float(args.pema_start) and step % max(1, int(args.pema_every)) == 0)
                or (args.max_steps > 0 and step >= args.max_steps - 1)
            ):
                opt.update_pema(gamma=float(args.pema_gamma))
                if model.use_head_bias and model.head_bias is not None:
                    if hb_pema is None or opt.pema_count <= 1:
                        hb_pema = model.head_bias.detach().float().clone()
                    else:
                        alpha_p = min(1.0, (float(args.pema_gamma) + 1.0) / float(opt.pema_count + 1))
                        hb_pema.lerp_(model.head_bias.detach().float(), alpha_p)
            if bool(args.swa_enable) and (
                (t_frac >= float(args.swa_start) and step % max(1, int(args.swa_every)) == 0)
                or (args.max_steps > 0 and step >= args.max_steps)
            ):
                opt.update_swa()
                if model.use_head_bias and model.head_bias is not None:
                    if hb_swa is None or opt.swa_count <= 1:
                        hb_swa = model.head_bias.detach().float().clone()
                    else:
                        hb_swa.lerp_(model.head_bias.detach().float(), 1.0 / float(opt.swa_count))

            should_finalize_now = (not finalized_in_clock) and (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (est_tot + avg_dt) >= step_budget_s)
            )

            if should_finalize_now:
                t_fin0 = time.perf_counter()
                model.eval()
                opt.sync_fp32_to_model()
                if model.use_head_bias and model.head_bias is not None:
                    hb_final_bak = model.head_bias.detach().float().clone()

                def _load_candidate_bank(bname: str) -> None:
                    if bname == "pema":
                        opt.sync_pema_to_model(spherical=True)
                        if hb_pema is not None and model.head_bias is not None:
                            model.head_bias.data.copy_(hb_pema)
                    elif bname == "half_pema":
                        opt.sync_half_pema_to_model(spherical=True)
                        if hb_pema is not None and hb_final_bak is not None and model.head_bias is not None:
                            hb_mid = 0.5 * (hb_final_bak + hb_pema)
                            hb_mid.sub_(torch.logsumexp(hb_mid, dim=0))
                            model.head_bias.data.copy_(hb_mid)
                    elif bname == "swa":
                        opt.sync_swa_to_model(spherical=True)
                        if hb_swa is not None and model.head_bias is not None:
                            model.head_bias.data.copy_(hb_swa)
                    else:
                        opt.restore_final_to_model()
                        if hb_final_bak is not None and model.head_bias is not None:
                            model.head_bias.data.copy_(hb_final_bak)

                eval_T = min(int(args.seq_len), max(st_T for st_T, _, _ in stages))
                raw_bpb, val_a_bytes = DP.eval_docs_tool_args_bpb(
                    model, ctok, toks_mmap, cats_mmap, base_offs, val_a_docs, rank, world, seq_len=eval_T
                )
                cand_scores = {"raw_final": round(raw_bpb, 6)}
                best_bank = "raw_final"
                best_bpb = raw_bpb

                if len(val_a_docs) > 0 and val_a_bytes > 0:
                    if bool(args.pema_enable) and opt.pema_count >= 1:
                        _load_candidate_bank("pema")
                        pema_bpb, _ = DP.eval_docs_tool_args_bpb(
                            model, ctok, toks_mmap, cats_mmap, base_offs, val_a_docs, rank, world, seq_len=eval_T
                        )
                        cand_scores["pema"] = round(pema_bpb, 6)
                        if pema_bpb < best_bpb - 1e-4:
                            best_bpb = pema_bpb
                            best_bank = "pema"

                        _load_candidate_bank("half_pema")
                        hp_bpb, _ = DP.eval_docs_tool_args_bpb(
                            model, ctok, toks_mmap, cats_mmap, base_offs, val_a_docs, rank, world, seq_len=eval_T
                        )
                        cand_scores["half_pema"] = round(hp_bpb, 6)
                        if hp_bpb < best_bpb - 1e-4:
                            best_bpb = hp_bpb
                            best_bank = "half_pema"

                    if bool(args.swa_enable) and opt.swa_count >= 1:
                        _load_candidate_bank("swa")
                        swa_bpb, _ = DP.eval_docs_tool_args_bpb(
                            model, ctok, toks_mmap, cats_mmap, base_offs, val_a_docs, rank, world, seq_len=eval_T
                        )
                        cand_scores["swa"] = round(swa_bpb, 6)
                        if swa_bpb < best_bpb - 1e-4:
                            best_bpb = swa_bpb
                            best_bank = "swa"

                    _load_candidate_bank(best_bank)

                # Rule 4: Fold 4-channel `DualSurface` into `embed.weight` & `lm_head.weight` INSIDE `clock`!
                model.fold_dual_surface_for_inference_()

                # Rule 4: Unseen-repo 3-level `ResBias + id_inv_tau[x_t]` calibration INSIDE `clock`!
                sel_inv_tau = 1.0
                sel_delta_alpha = 0.0
                if bool(args.temp_cal) and len(val_b_docs) > 0:
                    if bool(args.joint_cal):
                        temp_info = DP.calibrate_joint_3level_resbias_idtau(
                            model,
                            ctok,
                            toks_mmap,
                            cats_mmap,
                            base_offs,
                            val_b_docs,
                            val_a_docs,
                            rank,
                            world,
                            seq_len=eval_T,
                            canon_rep=canon_rep,
                            repo_ids=base_repo_ids,
                            rcap=float(args.cal_rcap),
                        )
                        sel_inv_tau = float(temp_info.get("scalar_inv_tau", 1.0))
                    else:
                        pv_cal = hb_prior_gpu if hb_prior_gpu is not None else model.head_bias
                        sel_inv_tau, sel_delta_alpha, _, temp_info = DP.calibrate_map2d_temp_and_prior(
                            model,
                            ctok,
                            toks_mmap,
                            cats_mmap,
                            base_offs,
                            val_b_docs,
                            val_a_docs,
                            rank,
                            world,
                            seq_len=eval_T,
                            prior_vec=pv_cal,
                        )
                        if abs(sel_inv_tau - 1.0) > 1e-6 or abs(sel_delta_alpha) > 1e-6:
                            with torch.no_grad():
                                if model.use_head_bias and model.head_bias is not None and pv_cal is not None and abs(sel_delta_alpha) > 1e-6:
                                    model.head_bias.data.add_(float(sel_delta_alpha) * pv_cal.float())
                                    model.head_bias.data.sub_(torch.logsumexp(model.head_bias.data, dim=0))
                                if abs(sel_inv_tau - 1.0) > 1e-6:
                                    model.lm_head.weight.data.mul_(float(sel_inv_tau))
                                    if model.use_head_bias and model.head_bias is not None:
                                        model.head_bias.data.mul_(float(sel_inv_tau))

                tournament_info = {
                    "selected_bank": best_bank,
                    "selected_inv_tau": round(sel_inv_tau, 4),
                    "selected_delta_alpha": round(sel_delta_alpha, 4),
                    "candidates_split_a": cand_scores,
                    "split_a_bytes": int(val_a_bytes),
                    "pema_count": int(opt.pema_count),
                    "swa_count": int(opt.swa_count),
                    "spike_rollbacks": int(spike_rollbacks),
                    "eval_s": round(time.perf_counter() - t_fin0, 2),
                }
                if rank == 0:
                    print(f"[tournament] {tournament_info}", flush=True)
                    if temp_info:
                        print(f"[map2d_cal] {temp_info}", flush=True)
                finalized_in_clock = True

            go = clock.stop()

            near_boundary = (
                step <= 4
                or (step % 8 == 0)
                or (not go)
                or should_finalize_now
                or (cur_stage_idx + 1 < len(stages) and abs(t_frac - cur_end_frac) < 0.025)
                or (args.max_steps == 0 and est_tot >= max(0.0, step_budget_s - 30.0))
            )
            if near_boundary:
                if rank == 0:
                    ctrl_t[0] = _now_s()
                if use_ddp:
                    dist.broadcast(ctrl_t, src=0)
                new_tot = float(ctrl_t.item())
                if step > last_sync_step and not should_finalize_now:
                    avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                last_sync_tot = new_tot
                last_sync_step = step
                elapsed_s = new_tot
            else:
                elapsed_s = last_sync_tot + (step - last_sync_step) * avg_dt

            if rank == 0 and (step == 1 or step % max(1, int(args.log_every)) == 0 or finalized_in_clock or not go):
                anll, acnt = args_stats_out
                args_nll = float((anll / acnt.clamp(min=1.0)).item())
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stg_ms = 1000.0 * stg_dt / max(1, stage_steps)
                stg_tok_s = (stage_steps * cur_B * cur_T) / stg_dt
                _gm = st.get("gnorm_muon", 0.0)
                _gh = st.get("gnorm_head", 0.0)
                gn_m = float(_gm.item()) if torch.is_tensor(_gm) else float(_gm)
                gn_h = float(_gh.item()) if torch.is_tensor(_gh) else float(_gh)
                print(
                    f"step={step:5d} S{cur_stage_idx+1}({cur_T}x{cur_B}) t={elapsed_s:6.1f}s "
                    f"ms={stg_ms:6.1f} tok/s={stg_tok_s/1e3:6.1f}K loss={float(ce_loss.item()):.4f} "
                    f"args_nll={args_nll:.4f} lr={lr_cur:.5f} hs={head_scale_cur:.3f} gn=({gn_m:.2f},{gn_h:.2f})",
                    flush=True,
                )

            stop_wall = args.max_steps == 0 and elapsed_s >= budget_s
            if finalized_in_clock or (not go) or stop_wall or (args.max_steps > 0 and step >= args.max_steps):
                stg_dt = max(1e-6, elapsed_s - stage_start_s)
                stage_log.append(
                    {
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "steps": stage_steps,
                        "end_s": round(elapsed_s, 2),
                        "ms_per_step": round(1000.0 * stg_dt / max(1, stage_steps), 2),
                    }
                )
                break

            # Stage transition + DDP-safe `AsyncMetadataScanner` hotswap + Stage-3 `ExtraShardPool` cooldown update
            t_frac_next = (
                (float(step) / float(max(1, args.max_steps)))
                if args.max_steps > 0
                else min(1.0, max(0.0, (elapsed_s - loop_start_s) / step_span_s))
            )
            if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                if args.max_steps == 0 and not near_boundary:
                    if rank == 0:
                        ctrl_t[0] = _now_s()
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    elapsed_s = float(ctrl_t.item())
                    last_sync_tot = elapsed_s
                    last_sync_step = step
                    t_frac_next = min(1.0, max(0.0, (elapsed_s - loop_start_s) / step_span_s))
                if t_frac_next >= cur_end_frac:
                    ep_next, frac_next = loader.cursor_state(stage_steps)
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append(
                        {
                            "stage": cur_stage_idx + 1,
                            "T": cur_T,
                            "B": cur_B,
                            "steps": stage_steps,
                            "end_s": round(elapsed_s, 2),
                            "ms_per_step": round(1000.0 * stg_dt / max(1, stage_steps), 2),
                        }
                    )
                    loader.stop()

                    if meta_pending:
                        clock.start()
                        hs_pkg = None
                        if rank == 0:
                            try:
                                raw_m2, meta_s2, meta_err2 = meta_scanner.try_join(max_wait_s=0.20, force_kill=False)
                                if raw_m2 is not None:
                                    intr_stub = {
                                        "repo_hashes": np.asarray(base_repo_ids, dtype=np.uint64),
                                        "prompt_hashes": np.arange(len(base_offs), dtype=np.uint64),
                                        "arg_cnts": np.ones(len(base_offs), dtype=np.int32),
                                        "resolved": np.full(len(base_offs), -1, dtype=np.int8),
                                        "repo_keys": [""] * len(base_offs),
                                    }
                                    act_m2 = DP.merge_meta(intr_stub, raw_m2)
                                    p_inc2, repo_ids2, sel_stats2 = DP.compute_r1safe_selection_plan(
                                        base_offs,
                                        act_m2,
                                        train_excl_set,
                                        repo_alpha=float(args.repo_alpha),
                                        res0_rel=float(args.res0_rel),
                                        q_r1_unsolved=float(args.q_r1_unsolved),
                                        dup_rel=float(args.dup_rel),
                                    )
                                    hs_pkg = ("swapped", p_inc2, repo_ids2, sel_stats2, round(meta_s2, 2))
                                elif meta_err2 == "running":
                                    hs_pkg = ("running", None, None, None, 0.0)
                                else:
                                    hs_pkg = ("done", None, None, None, 0.0)
                            except BaseException:
                                traceback.print_exc()
                                hs_pkg = ("done", None, None, None, 0.0)
                        if use_ddp:
                            hs_l = [hs_pkg]
                            dist.broadcast_object_list(hs_l, src=0)
                            hs_pkg = hs_l[0]
                        if hs_pkg[0] == "swapped":
                            meta_pending = False
                            _, base_p_inc, base_repo_ids, sel_stats2, meta_s2 = hs_pkg
                            resampler_box[0] = DP.GoldenEpochResampler(
                                base_p_inc, base_repo_ids, train_excl_set, seed=int(args.seed) + 777
                            )
                            epoch_cache.clear()
                            if rank == 0:
                                print(f"[meta_hotswap] dt={meta_s2:.2f}s sel={sel_stats2}", flush=True)
                        elif hs_pkg[0] == "done":
                            meta_pending = False
                        go = clock.stop()
                        if not go:
                            break

                    cur_stage_idx += 1
                    cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                    cur_batch_mult = float(cur_T * cur_B) / base_bt
                    is_cooldown_stg = cur_stage_idx == (len(stages) - 1)
                    if is_cooldown_stg and extra_pool is not None:
                        extra_pool.set_argdense_k(int(args.argdense_k_s3))
                        extra_pool.set_prop_alpha(float(args.prop_alpha_s3))
                        extra_pool.set_p_eof(float(args.p_eof_s3))
                    stage_steps = 0
                    stage_start_s = elapsed_s
                    loader = DP.StageLoader(
                        toks_mmap,
                        cats_mmap,
                        cur_T,
                        cur_B,
                        rank,
                        world,
                        int(args.seed) + 1000 + cur_stage_idx,
                        int(ctok.eos_id),
                        pack_one_row,
                        get_epoch_fn,
                        is_cooldown=is_cooldown_stg,
                        start_ep=ep_next,
                        start_frac=frac_next,
                        extra_pool=extra_pool,
                        extra_prob_fn=extra_prob_fn,
                        pin_memory=(device.type == "cuda"),
                    )
                    if rank == 0:
                        print(
                            f"[stage->S{cur_stage_idx+1}] t={elapsed_s:.1f}s step={step} T={cur_T} B={cur_B} "
                            f"bm={cur_batch_mult:.2f} cooldown={is_cooldown_stg}",
                            flush=True,
                        )

        # ======================================================================
        # 4. Clean Fallback Finalization + Atomic Checkpoint Save (`RECENT_FAILURES` N1: `step > 0`)
        # ======================================================================
        if loader is not None:
            loader.stop()
            loader = None
        _stop_extra_proc()
        if meta_scanner is not None:
            meta_scanner.try_join(max_wait_s=0.0, force_kill=True)
            meta_scanner = None

        if step <= 0:
            raise RuntimeError("Training terminated with 0 steps executed; refusing to save random initialization!")

        if not finalized_in_clock:
            if go:
                clock.start()
            model.eval()
            opt.sync_fp32_to_model()
            model.fold_dual_surface_for_inference_()
            if go:
                clock.stop()
            finalized_in_clock = True

        extra_served = {"t0": 0, "t1": 0}
        if extra_pool is not None:
            bs_t = torch.tensor(
                [int(extra_pool.bins_served.get("t0", 0)), int(extra_pool.bins_served.get("t1", 0))],
                dtype=torch.long,
                device=device,
            )
            if use_ddp:
                dist.all_reduce(bs_t, op=dist.ReduceOp.SUM)
            extra_served = {"t0": int(bs_t[0].item()), "t1": int(bs_t[1].item())}
            try:
                extra_pool.close()
            except Exception:
                pass
            extra_pool = None

        # Free optimizer, snapshot & workspace memory BEFORE rank-0 `torch.save`
        safe_snap = None
        hb_pema = hb_swa = hb_final_bak = hb_m = hb_v = None
        if ce_ws is not None:
            del ce_ws
        if mtp_mod is not None:
            del mtp_mod, mtp_opt
        del opt
        toks_mmap = cats_mmap = None
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

        if use_ddp:
            dist.barrier()

        save_err = None
        if rank == 0:
            try:
                ctok.save(custom_bpe_path)
                save_cfg = dict(model.c)
                save_cfg["checkpoint_loop"] = False
                save_cfg["emb_drop"] = 0.0
                save_cfg["use_dual_surface"] = False
                _atomic_write_json(os.path.join(args.out, "config.json"), save_cfg)
                sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
                _atomic_torch_save(os.path.join(args.out, "model.pt"), sd_cpu)

                train_meta = {
                    "steps": int(step),
                    "total_tokens": int(total_tokens),
                    "clock_seconds": round(float(clock.total()), 3),
                    "wall_seconds": round(time.perf_counter() - t_wall0, 3),
                    "wsd_stable_end": round(wsd_stable_end, 4),
                    "param_counts": p_counts,
                    "stages": stage_log,
                    "head_bias": prior_stats,
                    "extra_bins_served": extra_served,
                    "tournament": tournament_info,
                    "map2d_cal": temp_info,
                }
                _atomic_write_json(os.path.join(args.out, "train_meta.json"), train_meta)
                print(f"[done] {train_meta}", flush=True)
            except BaseException as exc:
                traceback.print_exc()
                save_err = repr(exc)

        if use_ddp:
            err_l = [save_err]
            dist.broadcast_object_list(err_l, src=0)
            save_err = err_l[0]
        _cleanup_shm()
        if use_ddp:
            dist.barrier()
        if save_err is not None:
            raise RuntimeError(f"Rank-0 checkpoint save failed: {save_err}")

    finally:
        if loader is not None:
            try:
                loader.stop()
            except Exception:
                pass
        _stop_extra_proc()
        _cleanup_shm()
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    main()
