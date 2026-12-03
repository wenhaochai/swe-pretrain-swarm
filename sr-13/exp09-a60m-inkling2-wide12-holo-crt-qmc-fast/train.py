import time; T0 = time.perf_counter()
"""[A][60m] 1-Pass Pure-Dense Wide-12L `Inkling 2 Mini` (`D=1536` + `HoloDual` + `CRT-K4 HydraOut234` + `QMC-ArgsWin` + `EB-HierTau`) Trainer (`sr-13` `exp09`).

Architecture & Training Stack (Group A — New Trunk, 1-Hour Fast-Lane `<= 3600s` Total incl. Scoring, Pure-Static `test_time_adaptation: false`, 100% Stateless 32K Scoring):
  1. Pure-Dense 1-Pass `Inkling 2 Mini` Wide-12L Trunk (`D=1536, I=4608, H=24, KV=4, hd=64`, `layers=12`, `loop_num_passes=1`;
     `BoundFull` `[S, S, S, F, S, S] x 2` (`swa_period=6`, `full_attn_offset=3`, `n_layers_per_attn_res_block=3`, `ar_reset_boundary=False`)
     with 2 full-32K causal layers `[L3, L9]` aligned on continuous `BlockAttnRes` boundary deposits `[0, 3, 6, 9]`;
     `HoloDual` 4-rate causal EMA bank (`layers[0].holo_projs`, `40` `(1536, 1536)` `MuonH` slices = `100.0%` 8-GPU ZeRO-1 occupancy) + `x0_mlp_gate` anchor;
     `inkling_attn_fourier` (`NEAR=64` exact + `NFREQ=32` DCT-II mid-band on FA3 + plain FA3 far-band, `FP32` `rel_proj.weight`);
     `inkling_attnres_v2` (`<=128 MiB` tiled scratch) + `inkling_canond_swiglu` (`sr10::canond_swiglu_packed_fwd` zero-copy packed Canon-D SwiGLU);
     `<eos>`-isolated `Smear` + `CRT-K4 HydraOut234` (`12` coprime prime tables `<32768`, `{2,3,4}`-gram `<eos>`-masked readout memory)).
  2. `CopyTikTok` 32K BPE (`SystemBodyMacro`) + Bilateral Compile-Away `DualSurface` (`InSurface` + `SurfHead`) +
     `emb_sqrtD` + Independent `lm_head` Init + Non-Holdout `JM8 ArgsOnly-LSE0` Prior + Uncapped Logits (`logit_softcap_mode="none"`) +
     SM90 `FusedDenseBF16CE` + Power-2 QMC Proportional `<tool_args>` Window Sampling (`args_win_pow=2.0`) +
     Runtime-Inferred Zero-Idle `AsyncExtraCuratedBuilder` (`DualCorpusView`, Stage-2 `[>=0.22 ep .. 0.76]`, back to `100%` `/data/train` at `0.76`) +
     8x ZeRO-1 `InklingZero1MuonH` (`lr_mult=0.86`, `wsd_decay=0.78`, `PEMA(0.78)` + `Sphere-SWA(0.86)` tournament on unseen `val_sel_docs`,
     and repo-disjoint unbiased `ResBias` + `3-Level Empirical-Bayes Hierarchical Newton id_inv_tau` calibration).
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
_tmp_root = f"{_jit_root}/tmp"
for _d in (_tmp_root, f"{_jit_root}/triton", f"{_jit_root}/inductor", f"{_jit_root}/torch_ext"):
    os.makedirs(_d, mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = _tmp_root
os.environ["TEMP"] = _tmp_root
os.environ["TMP"] = _tmp_root
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import tempfile
tempfile.tempdir = _tmp_root

import argparse
import datetime
import gc
import heapq
import json
import math
import shutil
import sys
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
import cuda_kernels as CK
import data_pipeline as DP
import extra_curated as EC
import lexical as LEX
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)

    # Pure-Dense 1-Pass Wide-12L `Inkling 2 Mini` trunk flags (`BoundFull [L3, L9]`, `blk=3`, `loop_num_passes=1`)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1536)
    ap.add_argument("--inter", type=int, default=4608)
    ap.add_argument("--heads", type=int, default=24)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--swa_period", type=int, default=6)
    ap.add_argument("--full_attn_offset", type=int, default=3)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--use_fourier_attn", type=int, default=1)
    ap.add_argument("--fourier_near", type=int, default=64)
    ap.add_argument("--fourier_nfreq", type=int, default=32)
    ap.add_argument("--sconv_kernel_size", type=int, default=4)
    ap.add_argument("--n_layers_per_attn_res_block", type=int, default=3)
    ap.add_argument("--ar_reset_boundary", type=int, default=0)
    ap.add_argument("--mlp_gate_softcap", type=float, default=4.0)
    ap.add_argument("--mlp_up_softcap", type=float, default=25.0)
    ap.add_argument("--logit_softcap_mode", type=str, default="none")
    ap.add_argument("--softcap", type=float, default=0.0)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=1)
    ap.add_argument("--checkpoint_loop", type=int, default=0)
    ap.add_argument("--split_ckpt_loop", type=int, default=0)
    ap.add_argument("--emb_sqrtD", type=int, default=1)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--smear_bias_init", type=float, default=-2.0)
    ap.add_argument("--smear_max", type=float, default=0.20)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_x0_mlp", type=int, default=1)
    ap.add_argument("--use_hydra_mem", type=int, default=0)
    ap.add_argument("--hydra_rows", type=int, default=8192)
    ap.add_argument("--hydra_head_dim", type=int, default=64)
    ap.add_argument("--hydra_heads", type=int, default=2)
    ap.add_argument("--hydra_source0", type=int, default=1)
    ap.add_argument("--use_hydra_out", type=int, default=1)
    ap.add_argument("--hydra_out_rows", type=int, default=32768)
    ap.add_argument("--hydra_out_heads", type=int, default=4)
    ap.add_argument("--hydra_out_dim", type=int, default=24)
    ap.add_argument("--hydra_gate_init", type=float, default=0.25)
    ap.add_argument("--use_canon_ac", type=int, default=1)
    ap.add_argument("--use_canon_d", type=int, default=1)
    ap.add_argument("--indep_head", type=int, default=1)
    ap.add_argument("--use_subscale", type=int, default=1)
    ap.add_argument("--attn_subscale_init", type=float, default=2.0)
    ap.add_argument("--mlp_subscale_init", type=float, default=0.5)
    ap.add_argument("--down_r", type=float, default=1.0)

    ap.add_argument("--use_surface_embed", type=int, default=1)
    ap.add_argument("--use_dual_head_surface", type=int, default=1)
    ap.add_argument("--use_head_marginal", type=int, default=1)
    ap.add_argument("--head_marginal_mode", type=str, default="jm")
    ap.add_argument("--head_marginal_mass", type=float, default=8.0)
    ap.add_argument("--use_res_bias", type=int, default=1)
    ap.add_argument("--use_id_inv_tau", type=int, default=1)
    ap.add_argument("--idtau_fit_docs", type=int, default=48)
    ap.add_argument("--use_pmi_init", type=int, default=0)
    ap.add_argument("--pmi_rank", type=int, default=0)
    ap.add_argument("--pmi_pairs", type=int, default=4194304)

    # Batch, 2-Stage Context (`16Kx16 -> 32Kx8`, constant `262,144` tok/step) & Hyperball `MuonH` + `WSD(0.78)`
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--prog_2stage", type=int, default=1)
    ap.add_argument("--prog_3stage", type=int, default=0)
    ap.add_argument("--stage3_accum", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.20)
    ap.add_argument("--stage2_end", type=float, default=0.70)
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", "0.86")))
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--cd_power", type=float, default=1.00)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--cd_beta2", type=int, default=1)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--horizon_b2", type=int, default=1)
    ap.add_argument("--head_row_eq", type=float, default=0.0)
    ap.add_argument("--embed_wd", type=float, default=0.004)
    ap.add_argument("--wd_emb_anneal", type=int, default=2)
    ap.add_argument("--fast_gate_lr_mult", type=float, default=3.0)
    ap.add_argument("--fball_final_scale", type=float, default=1.00)
    ap.add_argument("--embed_drop_p", type=float, default=0.0)
    ap.add_argument("--head_drop_p", type=float, default=0.0)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start", type=float, default=0.86)
    ap.add_argument("--swa_late_start", type=float, default=0.91)
    ap.add_argument("--bema_gamma", type=float, default=0.0)
    ap.add_argument("--swa_every", type=int, default=6)
    ap.add_argument("--pema_gamma", type=float, default=3.00)
    ap.add_argument("--pema_start", type=float, default=0.78)
    ap.add_argument("--pema_every", type=int, default=5)
    ap.add_argument("--cal_head_temp", type=int, default=1)

    # Data pipeline / CopyTikTok BPE + Power-2 QMC `<tool_args>` Windows + Async Curated `/data/train/extra/`
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--args_win_pow", type=float, default=2.0)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--meta_timeout_s", type=float, default=260.0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=600.0)
    ap.add_argument("--tier_a_frac", type=float, default=0.88)
    ap.add_argument("--repo_alpha", type=float, default=0.30)
    ap.add_argument("--res0_rel", type=float, default=0.33)
    ap.add_argument("--dup_rel", type=float, default=0.28)
    ap.add_argument("--holdout_docs_total", type=int, default=96)
    ap.add_argument("--use_extra_data", type=int, default=2)
    ap.add_argument("--extra_max_toks", type=int, default=260000000)
    ap.add_argument("--extra_min_primary_epochs", type=float, default=0.22)
    ap.add_argument("--extra_w_t0", type=float, default=0.20)
    ap.add_argument("--extra_w_t1", type=float, default=0.06)
    ap.add_argument("--extra_end_frac", type=float, default=0.76)
    ap.add_argument("--extra_smoke_test", type=int, default=0)

    # 10-Category loss weights + HomoConj-CE + Optional ToolCall MTP-{2,3}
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
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--beta_conj_max", type=float, default=0.10)
    ap.add_argument("--mtp2_weight", type=float, default=0.0)
    ap.add_argument("--mtp3_weight", type=float, default=0.0)
    ap.add_argument("--mtp_cap", type=int, default=3072)

    # CE Workspace, Safety Preflights, Eval Milestones & 1-Hour (`<= 3600s` total incl. scoring) Wall Cap
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--target_train_wall", type=float, default=float(os.environ.get("NANOTB_TARGET_TRAIN_WALL", "3455.0")))
    ap.add_argument("--undeclared_wall_cap", type=float, default=3465.0)
    ap.add_argument("--post_reserve_s", type=float, default=58.0)
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "-1")))
    ap.add_argument("--preflight_smoke", type=int, default=0)
    ap.add_argument("--allow_zero_steps", type=int, default=0)
    ap.add_argument("--eval_every_steps", type=int, default=1200)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=25)
    return ap.parse_args()


def resolve_train_split_dir(data_arg: str) -> str:
    """Resolves `/data/train` cleanly whether `--data` is passed as `/data/train` or `/data` (never touches `dev`)."""
    if os.path.isfile(os.path.join(data_arg, "tokens.bin")) and os.path.isfile(os.path.join(data_arg, "offsets.npy")):
        return data_arg
    sub = os.path.join(data_arg, "train")
    if os.path.isfile(os.path.join(sub, "tokens.bin")) and os.path.isfile(os.path.join(sub, "offsets.npy")):
        return sub
    raise FileNotFoundError(f"Could not find train split tokens.bin/offsets.npy in {data_arg} or {sub}")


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
            z = torch.empty(lin.weight.shape, dtype=torch.float32, device="cpu")
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(device=lin.weight.device, dtype=lin.weight.dtype))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32, device="cpu")
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(device=self.w_proj.weight.device, dtype=self.w_proj.weight.dtype))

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
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 31337)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


CONTROL_STEP_KNOTS = ((0.0, 0.0), (822.0 / 3354.0, 0.20), (2742.0 / 3354.0, 0.70), (1.0, 1.0))


def step_clock_frac(s_frac: float) -> float:
    s_frac = min(1.0, max(0.0, float(s_frac)))
    for (s0, c0), (s1, c1) in zip(CONTROL_STEP_KNOTS, CONTROL_STEP_KNOTS[1:]):
        if s_frac <= s1:
            return c0 + (c1 - c0) * (s_frac - s0) / max(1e-12, s1 - s0)
    return 1.0


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 30,
    wsd_decay: float = 0.22,
    cd_power: float = 1.00,
    min_lr_frac: float = 0.02,
    anneal_start: float = 0.68,
    anneal_min: float = 0.15,
    mom_cooldown: bool = True,
    cd_beta2: bool = True,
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
        decay_curve = (1.0 - cd_prog) ** float(cd_power)
        wsd_f = max(min_lr_frac, min_lr_frac + (1.0 - min_lr_frac) * decay_curve)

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
    b2_cd_frac = cd_prog if cd_beta2 else 0.0
    return lr, af, mom_cd_frac, b2_cd_frac, cd_prog


def build_eval_windows(doc_list, offs: np.ndarray, cats_mmap: np.ndarray, seq_len: int, smoke_mode: bool = False):
    """Builds `(doc_idx, abs_lo, abs_hi, sf)` windows sorted longest-first for LPT multi-GPU sharding."""
    S = max(1, seq_len // 2)
    wins = []
    for doc in doc_list:
        d_lo, d_hi = int(offs[doc, 0]), int(offs[doc, 1])
        n_tok = d_hi - d_lo
        if n_tok <= 2:
            continue
        if smoke_mode and n_tok > seq_len:
            d_lo = d_hi - seq_len
            n_tok = seq_len
        lo, prev = 0, 0
        while lo < n_tok:
            hi = min(lo + seq_len, n_tok)
            sf = max(1, prev - lo)
            if hi > lo + sf:
                tags = cats_mmap[d_lo + lo + sf : d_lo + hi]
                if bool(((tags == 6) | (tags == 7)).any()):
                    wins.append((int(doc), d_lo + lo, d_lo + hi, sf))
            if hi == n_tok:
                break
            prev = hi
            lo += S
    wins.sort(key=lambda w: (-(w[2] - w[1]), w[0], w[1]))
    return wins


def shard_windows_lpt(wins: list, rank: int, world: int) -> list:
    if world <= 1 or not wins:
        return list(wins)
    heap = [(0, r) for r in range(world)]
    heapq.heapify(heap)
    buckets = [[] for _ in range(world)]
    for w in wins:
        load, r = heapq.heappop(heap)
        buckets[r].append(w)
        L = w[2] - w[1]
        heapq.heappush(heap, (load + L * L, r))
    return buckets[rank]


@torch.no_grad()
def eval_windows_tool_args_bpb(
    model: M.Inkling2Mini,
    wh_fp32: torch.Tensor,
    ctok: M.CopyTikTok,
    toks,
    cats_mmap,
    my_wins: list,
    device: torch.device,
    use_ddp: bool,
    deadline_t: float = None,
    id_tau_override: torch.Tensor = None,
) -> float:
    """LPT-window-sharded `tool_args` BPB evaluator (`asym23`/`tanh30` + `head_bias` + `id_inv_tau` exact)."""
    was_training = model.training
    model.eval()
    model.mark_weights_dirty()
    eos_id = int(model.c["eos_id"])
    V = int(model.c["vocab"])
    sc_mode = str(model.c.get("logit_softcap_mode", "asym23")).strip().lower()
    cap = float(model.c.get("softcap", 30.0))
    ln2 = math.log(2.0)
    tot_bits = 0.0
    tot_bytes = 0.0
    hb_fp32 = model.head_bias.float()
    has_hb = bool((hb_fp32.abs().max() > 0).item())
    tau_vec = id_tau_override if id_tau_override is not None else (
        model.id_inv_tau if bool(model.c.get("use_id_inv_tau", True)) else None
    )
    use_id_tau = (
        tau_vec is not None
        and tau_vec.numel() == V
        and bool(((tau_vec.float() - 1.0).abs().max() > 1e-7).item())
    )
    tau_f32 = tau_vec.float() if use_id_tau else None

    try:
        with M.uncompiled_blocks():
            for _, a_lo, a_hi, sf in my_wins:
                if deadline_t is not None and time.perf_counter() >= deadline_t:
                    break
                ids_np = np.asarray(toks[a_lo:a_hi], dtype=np.int64)
                tags_np = np.asarray(cats_mmap[a_lo:a_hi], dtype=np.uint8)
                T_w = len(ids_np)
                if T_w <= sf:
                    continue
                arg_mask = (tags_np[sf:] == 6) | (tags_np[sf:] == 7)
                if not bool(arg_mask.any()):
                    continue
                arg_bytes = float(ctok.pb_lens[ids_np[sf:][arg_mask]].sum())
                if arg_bytes <= 0.0:
                    continue

                ids_2d = torch.from_numpy(ids_np)[None].to(device=device, dtype=torch.long)
                ids_1d = ids_2d.reshape(-1)
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                h = model.hidden(ids_1d, cu, mx)

                rel_pos = np.flatnonzero(arg_mask)
                pred_pos = torch.from_numpy(rel_pos + (sf - 1)).to(device=device, dtype=torch.long)
                cur_ids = ids_1d.index_select(0, pred_pos)
                tgt_ids = torch.from_numpy(ids_np[sf:][rel_pos]).to(device=device, dtype=torch.long)
                h_sel = h.index_select(0, pred_pos).float()
                n_sel = h_sel.shape[0]
                bits_w = 0.0
                for c0 in range(0, n_sel, 2048):
                    c1 = min(c0 + 2048, n_sel)
                    raw_c = torch.mm(h_sel[c0:c1], wh_fp32.t())
                    logits_c = M.apply_logit_softcap(raw_c, sc_mode, cap)
                    if has_hb:
                        logits_c = logits_c + hb_fp32
                    if tau_f32 is not None:
                        logits_c = logits_c * tau_f32.index_select(0, cur_ids[c0:c1]).unsqueeze(-1)
                    nll_c = F.cross_entropy(logits_c, tgt_ids[c0:c1], reduction="sum")
                    bits_w += float(nll_c.double().item()) / ln2
                tot_bits += bits_w
                tot_bytes += arg_bytes
    finally:
        if was_training:
            model.mark_weights_dirty()
            model.train()

    vec = torch.tensor([tot_bits, tot_bytes], dtype=torch.float64, device=device)
    if use_ddp and dist.is_initialized():
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    denom = float(vec[1].item())
    return float(vec[0].item() / denom) if denom > 0.0 else float("inf")


def _doc_repo_key(d_i: int, meta, repo_hints: list, prompt_hashes: np.ndarray) -> str:
    m_repos = meta[1] if (meta is not None and len(meta) >= 2) else None
    if m_repos is not None and 0 <= d_i < len(m_repos) and m_repos[d_i]:
        return f"r:{m_repos[d_i]}"
    if repo_hints and 0 <= d_i < len(repo_hints) and repo_hints[d_i]:
        return f"h:{repo_hints[d_i]}"
    return f"p:{int(prompt_hashes[d_i])}"


def _build_repo_disjoint_holdout_plan(
    cal_docs: list,
    n_docs: int,
    meta,
    repo_hints: list,
    prompt_hashes: np.ndarray,
    extra_excl_docs=None,
):
    """Splits `cal_docs` by repository into strictly repo-disjoint `(aux_cal_docs, val_sel_docs)` and expands
    `train_excl_docs` so 100% of trajectories sharing any holdout repository are excluded from training & priors.
    Also assigns deterministic repo slot IDs `0..n_aux-1` and `0..n_val-1` for unbiased repo-capped calibration.
    """
    repo_groups = {}
    for d in cal_docs:
        di = int(d)
        rk = _doc_repo_key(di, meta, repo_hints, prompt_hashes)
        repo_groups.setdefault(rk, []).append(di)

    sorted_rks = sorted(repo_groups.keys(), key=lambda rk: (EC.hash_repo_key(rk), rk))
    if len(sorted_rks) >= 2:
        aux_rks = sorted_rks[0::2]
        val_rks = sorted_rks[1::2]
    else:
        aux_rks = list(sorted_rks)
        val_rks = list(sorted_rks)

    aux_rk_to_slot = {rk: idx for idx, rk in enumerate(aux_rks)}
    val_rk_to_slot = {rk: idx for idx, rk in enumerate(val_rks)}
    aux_cal_docs = sorted(d for rk in aux_rks for d in repo_groups[rk])
    val_sel_docs = sorted(d for rk in val_rks for d in repo_groups[rk])

    hold_rks = set(sorted_rks)
    excl = set(int(d) for d in cal_docs)
    if extra_excl_docs is not None:
        excl.update(int(d) for d in extra_excl_docs)
    for d_i in range(int(n_docs)):
        if _doc_repo_key(d_i, meta, repo_hints, prompt_hashes) in hold_rks:
            excl.add(d_i)

    aux_slot_of_doc = np.zeros(int(n_docs), dtype=np.int32)
    val_slot_of_doc = np.zeros(int(n_docs), dtype=np.int32)
    for rk, slot in aux_rk_to_slot.items():
        for d in repo_groups[rk]:
            if 0 <= d < int(n_docs):
                aux_slot_of_doc[d] = int(slot)
    for rk, slot in val_rk_to_slot.items():
        for d in repo_groups[rk]:
            if 0 <= d < int(n_docs):
                val_slot_of_doc[d] = int(slot)

    return (
        aux_cal_docs,
        val_sel_docs,
        sorted(excl),
        aux_slot_of_doc,
        val_slot_of_doc,
        max(1, len(aux_rks)),
        max(1, len(val_rks)),
    )


@torch.no_grad()
def fit_and_select_post_calibration(
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    canon_lut: np.ndarray,
    surface_rows_saved,
    toks,
    cats_mmap,
    aux_wins_my: list,
    val_wins_my: list,
    aux_slot_of_doc: np.ndarray,
    val_slot_of_doc: np.ndarray,
    n_aux_repos: int,
    device: torch.device,
    use_ddp: bool,
    smoke_mode: bool = False,
    use_res_bias: bool = True,
    use_id_inv_tau: bool = True,
    pseudo_ms: tuple = (24.0, 48.0, 96.0, 192.0),
    scalar_taus: tuple = (0.97, 0.99, 1.01, 1.03),
    max_fit_rows_per_rank: int = 98304,
) -> dict:
    """Zero-leakage repo-disjoint post-loop calibration (`aux_cal` -> `val_sel`, 1 cached trunk pass per split):
      1. Unbiased repo-length-capped (`w_i = min(1, 2048 / N_{r_i})`) diagonal-Newton `ResBias` folded into `head_bias`.
      2. Unbiased prefix-repo-capped (`w_i = min(1, 3 / c_{r_i, x_i})`) 3-Level Empirical-Bayes Hierarchical Newton
         `id_inv_tau` (`1.0 -> global -> 32 lexical/byte-len buckets -> canonical surface owner -> token`).
      3. Strict split-half (`even` vs `odd` unseen repos) OOS gating on unweighted `val_sel` BPB; zero local-clock breaks.
    """
    model.eval()
    model.mark_weights_dirty()
    eos_id = int(model.c["eos_id"])
    V = int(model.c["vocab"])
    D = int(model.c["hidden"])
    wh_fp32 = model.lm_head.weight.float()
    hb_fp32 = model.head_bias.float().clone()
    sc_mode = str(model.c.get("logit_softcap_mode", "none")).strip().lower()
    cap = float(model.c.get("softcap", 30.0))
    ln2 = math.log(2.0)
    feat_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
    pb_lens_gpu = torch.from_numpy(np.asarray(ctok.pb_lens[:V], dtype=np.float32)).to(device=device)

    def _collect_cal_features(my_wins: list, slot_of_doc: np.ndarray, row_cap: int):
        h_chunks, ic_chunks, tc_chunks, rp_chunks, by_chunks = [], [], [], [], []
        acc_rows = 0
        with M.uncompiled_blocks():
            for doc_i, a_lo, a_hi, sf in my_wins:
                if row_cap > 0 and acc_rows >= row_cap:
                    break
                ids_np = np.asarray(toks[a_lo:a_hi], dtype=np.int64)
                tags_np = np.asarray(cats_mmap[a_lo:a_hi], dtype=np.uint8)
                if len(ids_np) <= sf:
                    continue
                arg_mask = (tags_np[sf:] == 6) | (tags_np[sf:] == 7)
                if not bool(arg_mask.any()):
                    continue
                rel_pos = np.flatnonzero(arg_mask)
                if row_cap > 0 and acc_rows + len(rel_pos) > row_cap:
                    rel_pos = rel_pos[: row_cap - acc_rows]
                if len(rel_pos) == 0:
                    continue
                ids_2d = torch.from_numpy(ids_np)[None].to(device=device, dtype=torch.long)
                ids_1d = ids_2d.reshape(-1)
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                h = model.hidden(ids_1d, cu, mx)
                pred_pos = torch.from_numpy(rel_pos + (sf - 1)).to(device=device, dtype=torch.long)
                tc_t = torch.from_numpy(ids_np[sf:][rel_pos]).to(device=device, dtype=torch.long)
                by_t = pb_lens_gpu.index_select(0, tc_t)
                r_slot = int(slot_of_doc[int(doc_i)]) if (0 <= int(doc_i) < len(slot_of_doc)) else 0
                h_chunks.append(h.index_select(0, pred_pos).detach().to(dtype=feat_dt))
                ic_chunks.append(ids_1d.index_select(0, pred_pos).detach())
                tc_chunks.append(tc_t)
                rp_chunks.append(torch.full((len(rel_pos),), r_slot, dtype=torch.long, device=device))
                by_chunks.append(by_t)
                acc_rows += int(len(rel_pos))
        if h_chunks:
            return (
                torch.cat(h_chunks, dim=0),
                torch.cat(ic_chunks, dim=0),
                torch.cat(tc_chunks, dim=0),
                torch.cat(rp_chunks, dim=0),
                torch.cat(by_chunks, dim=0),
            )
        return (
            torch.empty((0, D), dtype=feat_dt, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.long, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
        )

    h_fit, ic_fit, tc_fit, rp_fit, _by_fit = _collect_cal_features(aux_wins_my, aux_slot_of_doc, max_fit_rows_per_rank)
    h_val, ic_val, tc_val, rp_val, by_val = _collect_cal_features(val_wins_my, val_slot_of_doc, 0)

    n_fit_loc = int(h_fit.shape[0])
    n_val_loc = int(h_val.shape[0])
    cnt_vec = torch.tensor(
        [
            float(n_fit_loc),
            float(n_val_loc),
            float(by_val.double().sum().item()) if n_val_loc > 0 else 0.0,
            float(by_val[(rp_val & 1) == 0].double().sum().item()) if n_val_loc > 0 else 0.0,
            float(by_val[(rp_val & 1) == 1].double().sum().item()) if n_val_loc > 0 else 0.0,
        ],
        dtype=torch.float64,
        device=device,
    )
    if use_ddp and dist.is_initialized():
        dist.all_reduce(cnt_vec, op=dist.ReduceOp.SUM)
    fit_rows_tot = int(round(float(cnt_vec[0].item())))
    val_rows_tot = int(round(float(cnt_vec[1].item())))
    bytes_full = float(cnt_vec[2].item())
    bytes_even = float(cnt_vec[3].item())
    bytes_odd = float(cnt_vec[4].item())

    if bytes_full <= 0.0:
        del h_fit, ic_fit, tc_fit, rp_fit, h_val, ic_val, tc_val, rp_val, by_val
        return {"chosen": "tau_1.00", "res_bias_chosen": "rb_none", "fit_rows": fit_rows_tot, "val_rows": val_rows_tot, "scores": {}}

    even_val_mask = (rp_val & 1) == 0 if n_val_loc > 0 else torch.empty((0,), dtype=torch.bool, device=device)
    n_fit_slots = max(1, int(n_aux_repos))

    # --- Step A: Repo-disjoint unbiased diagonal-Newton `ResBias` (`w_i = min(1, 2048 / N_{r_i})`) ---
    rb_chosen = "rb_none"
    rb_scores = {}
    rb_lams = (96.0, 192.0, 384.0)
    if use_res_bias and fit_rows_tot >= 64:
        rp_cnt = torch.zeros(n_fit_slots, dtype=torch.float64, device=device)
        if n_fit_loc > 0:
            rp_clamped = rp_fit.clamp(0, n_fit_slots - 1)
            rp_cnt.scatter_add_(0, rp_clamped, torch.ones(n_fit_loc, dtype=torch.float64, device=device))
        else:
            rp_clamped = rp_fit
        if use_ddp and dist.is_initialized():
            dist.all_reduce(rp_cnt, op=dist.ReduceOp.SUM)
        w_repo = (
            torch.clamp(2048.0 / rp_cnt.index_select(0, rp_clamped).float().clamp_min(1.0), max=1.0)
            if n_fit_loc > 0
            else torch.empty((0,), dtype=torch.float32, device=device)
        )

        K_rb = len(rb_lams)
        lam_rb = torch.tensor(rb_lams, dtype=torch.float64, device=device).unsqueeze(1)
        delta_b = torch.zeros((K_rb, V), dtype=torch.float64, device=device)
        gh_rb = torch.zeros((2, K_rb, V), dtype=torch.float64, device=device)
        for _ in range(6):
            gh_rb.zero_()
            for c0 in range(0, n_fit_loc, 1024):
                c1 = min(c0 + 1024, n_fit_loc)
                raw_c = torch.mm(h_fit[c0:c1].float(), wh_fp32.t())
                base_c = M.apply_logit_softcap(raw_c, sc_mode, cap) + hb_fp32
                w_c = w_repo[c0:c1]
                tc_c = tc_fit[c0:c1]
                g_tgt = torch.bincount(tc_c, weights=w_c, minlength=V)[:V].double()
                for k_i in range(K_rb):
                    p_k = torch.softmax(base_c + delta_b[k_i].float(), dim=-1)
                    wp_k = w_c.unsqueeze(1) * p_k
                    gh_rb[0, k_i].add_(wp_k.sum(dim=0).double() - g_tgt)
                    gh_rb[1, k_i].add_((wp_k * (1.0 - p_k)).sum(dim=0).double())
            if use_ddp and dist.is_initialized():
                dist.all_reduce(gh_rb, op=dist.ReduceOp.SUM)
            step_b = (gh_rb[0] + lam_rb * delta_b) / (gh_rb[1] + lam_rb).clamp_min(1e-6)
            delta_b = (delta_b - step_b.clamp(-0.25, 0.25)).clamp(-0.85, 0.85)
            tot_hb = hb_fp32.double().unsqueeze(0) + delta_b
            lse_hb = torch.logsumexp(tot_hb, dim=-1, keepdim=True)
            delta_b = (tot_hb - lse_hb) - hb_fp32.double().unsqueeze(0)

        rb_names = ["rb_none"] + [f"rb_l{int(lv)}" for lv in rb_lams]
        rb_cands = [torch.zeros(V, dtype=torch.float32, device=device)] + [delta_b[k_i].float().clone() for k_i in range(K_rb)]
        C_rb = len(rb_cands)
        rb_bits = torch.zeros((3, C_rb), dtype=torch.float64, device=device)
        for c0 in range(0, n_val_loc, 1024):
            c1 = min(c0 + 1024, n_val_loc)
            raw_c = torch.mm(h_val[c0:c1].float(), wh_fp32.t())
            base_c = M.apply_logit_softcap(raw_c, sc_mode, cap) + hb_fp32
            tc_c = tc_val[c0:c1]
            ev_c = even_val_mask[c0:c1]
            for j in range(C_rb):
                nll_vec = F.cross_entropy(base_c + rb_cands[j], tc_c, reduction="none").double() / ln2
                rb_bits[0, j] += nll_vec.sum()
                rb_bits[1, j] += nll_vec[ev_c].sum()
                rb_bits[2, j] += nll_vec[~ev_c].sum()
        if use_ddp and dist.is_initialized():
            dist.all_reduce(rb_bits, op=dist.ReduceOp.SUM)

        rb_full = [float(rb_bits[0, j].item() / bytes_full) for j in range(C_rb)]
        rb_even = [float(rb_bits[1, j].item() / bytes_even) if bytes_even > 0.0 else rb_full[j] for j in range(C_rb)]
        rb_odd = [float(rb_bits[2, j].item() / bytes_odd) if bytes_odd > 0.0 else rb_full[j] for j in range(C_rb)]
        rb_scores = {rb_names[j]: round(rb_full[j], 6) for j in range(C_rb) if math.isfinite(rb_full[j])}
        req_rb = 0.0 if smoke_mode else 8e-5
        tol_rb = 1e-3 if smoke_mode else 1.5e-5
        best_rb = 0
        best_rb_bpb = rb_full[0]
        for j in range(1, C_rb):
            if (
                math.isfinite(rb_full[j])
                and rb_full[j] < best_rb_bpb
                and rb_full[j] <= rb_full[0] - req_rb
                and rb_even[j] <= rb_even[0] + tol_rb
                and rb_odd[j] <= rb_odd[0] + tol_rb
            ):
                best_rb = j
                best_rb_bpb = rb_full[j]
        if best_rb > 0:
            hb_fp32 = (hb_fp32 + rb_cands[best_rb]).contiguous()
            model.head_bias.copy_(hb_fp32)
            rb_chosen = rb_names[best_rb]
        del delta_b, gh_rb, rb_cands, rb_bits

    has_hb = bool((hb_fp32.abs().max() > 0).item())

    # --- Step B: Unbiased 3-Level Empirical-Bayes Hierarchical Newton `id_inv_tau` ---
    cand_names = ["tau_1.00"]
    cand_vecs = [torch.ones(V, dtype=torch.float32, device=device)]
    for st in scalar_taus:
        cand_names.append(f"scalar_{st:.2f}")
        cand_vecs.append(torch.full((V,), 1.0 / float(st), dtype=torch.float32, device=device))

    if use_id_inv_tau and fit_rows_tot >= 64:
        cnt_rp_ic = torch.zeros((n_fit_slots, V), dtype=torch.int32, device=device)
        if n_fit_loc > 0:
            flat_key = rp_fit.clamp(0, n_fit_slots - 1) * V + ic_fit
            cnt_rp_ic.view(-1).scatter_add_(0, flat_key, torch.ones(n_fit_loc, dtype=torch.int32, device=device))
        else:
            flat_key = ic_fit
        if use_ddp and dist.is_initialized():
            dist.all_reduce(cnt_rp_ic, op=dist.ReduceOp.SUM)
        w_cur = (
            torch.clamp(3.0 / cnt_rp_ic.view(-1).index_select(0, flat_key).float().clamp_min(1.0), max=1.0)
            if n_fit_loc > 0
            else torch.empty((0,), dtype=torch.float32, device=device)
        )
        del cnt_rp_ic

        bkt_np = np.zeros(V, dtype=np.int64)
        n_cl = len(canon_lut) if canon_lut is not None else 0
        for v_i in range(V):
            cb = (int(canon_lut[v_i]) & 7) if v_i < n_cl else 0
            bl = int(ctok.pb_lens[v_i])
            lb = 0 if bl <= 1 else (1 if bl <= 3 else (2 if bl <= 7 else 3))
            bkt_np[v_i] = cb * 4 + lb
        bkt_id = torch.from_numpy(bkt_np).to(device=device, dtype=torch.long)
        own_id = (
            surface_rows_saved.to(device=device, dtype=torch.long)
            if (surface_rows_saved is not None and int(surface_rows_saved.numel()) == V)
            else torch.arange(V, device=device, dtype=torch.long)
        )
        own_bkt = bkt_id.index_select(0, own_id)

        K_eb = len(pseudo_ms)
        flat_ms = (48.0, 96.0)
        K_tot = K_eb + len(flat_ms)
        s_mat = torch.ones((K_tot, V), dtype=torch.float64, device=device)
        s_glob = torch.ones(K_eb, dtype=torch.float64, device=device)
        s_bkt = torch.ones((K_eb, 32), dtype=torch.float64, device=device)
        s_own = torch.ones((K_eb, V), dtype=torch.float64, device=device)
        gh = torch.zeros((2, K_tot, V), dtype=torch.float64, device=device)

        for _ in range(6):
            gh.zero_()
            for c0 in range(0, n_fit_loc, 1024):
                c1 = min(c0 + 1024, n_fit_loc)
                raw_c = torch.mm(h_fit[c0:c1].float(), wh_fp32.t())
                z_c = M.apply_logit_softcap(raw_c, sc_mode, cap)
                if has_hb:
                    z_c = z_c + hb_fp32
                z0 = z_c - z_c.max(dim=-1, keepdim=True).values
                ic_c = ic_fit[c0:c1]
                tc_c = tc_fit[c0:c1]
                wc_d = w_cur[c0:c1].double()
                z0_tgt = z0.gather(1, tc_c.unsqueeze(1)).squeeze(1)
                s_f32 = s_mat.float()
                for k_i in range(K_tot):
                    sc = s_f32[k_i].index_select(0, ic_c)
                    w = torch.exp(z0 * sc.unsqueeze(-1))
                    Z_sum = w.sum(dim=-1)
                    wz = w * z0
                    mu0 = wz.sum(dim=-1) / Z_sum
                    e2 = (wz * z0).sum(dim=-1) / Z_sum
                    var = (e2 - mu0.square()).clamp_min(0.0)
                    gh[0, k_i].scatter_add_(0, ic_c, wc_d * (mu0 - z0_tgt).double())
                    gh[1, k_i].scatter_add_(0, ic_c, wc_d * var.double())
            if use_ddp and dist.is_initialized():
                dist.all_reduce(gh, op=dist.ReduceOp.SUM)

            for k_i, m_val in enumerate(pseudo_ms):
                g_v = gh[0, k_i]
                H_v = gh[1, k_i]
                g0 = g_v.sum()
                H0 = H_v.sum()
                ds0 = ((g0 + 64.0 * (s_glob[k_i] - 1.0)) / (H0 + 64.0).clamp_min(1e-6)).clamp(-0.15, 0.15)
                s_glob[k_i] = (s_glob[k_i] - ds0).clamp(0.80, 1.25)

                g_b = torch.zeros(32, dtype=torch.float64, device=device).scatter_add_(0, bkt_id, g_v)
                H_b = torch.zeros(32, dtype=torch.float64, device=device).scatter_add_(0, bkt_id, H_v)
                ds_b = ((g_b + 96.0 * (s_bkt[k_i] - s_glob[k_i])) / (H_b + 96.0).clamp_min(1e-6)).clamp(-0.18, 0.18)
                s_bkt[k_i] = (s_bkt[k_i] - ds_b).clamp(0.76, 1.32)

                g_u = torch.zeros(V, dtype=torch.float64, device=device).scatter_add_(0, own_id, g_v)
                H_u = torch.zeros(V, dtype=torch.float64, device=device).scatter_add_(0, own_id, H_v)
                prior_u = s_bkt[k_i].index_select(0, own_bkt)
                ds_u = ((g_u + 64.0 * (s_own[k_i] - prior_u)) / (H_u + 64.0).clamp_min(1e-6)).clamp(-0.20, 0.20)
                s_own[k_i] = (s_own[k_i] - ds_u).clamp(0.74, 1.35)

                prior_v = s_own[k_i].index_select(0, own_id)
                m_f = float(m_val)
                ds_v = ((g_v + m_f * (s_mat[k_i] - prior_v)) / (H_v + m_f).clamp_min(1e-6)).clamp(-0.20, 0.20)
                s_mat[k_i] = (s_mat[k_i] - ds_v).clamp(0.72, 1.38)

            for f_i, fm_val in enumerate(flat_ms):
                rk = K_eb + f_i
                g_v = gh[0, rk]
                H_v = gh[1, rk]
                ds_f = ((g_v + float(fm_val) * (s_mat[rk] - 1.0)) / (H_v + float(fm_val)).clamp_min(1e-6)).clamp(-0.20, 0.20)
                s_mat[rk] = (s_mat[rk] - ds_f).clamp(0.72, 1.38)

        cand_names.append("eb_bkt_only")
        cand_vecs.append(s_bkt[1 if K_eb > 1 else 0].index_select(0, bkt_id).float().clone())
        for k_i, m_val in enumerate(pseudo_ms):
            cand_names.append(f"ebtau_m{int(m_val)}")
            cand_vecs.append(s_mat[k_i].float().clone())
        for f_i, fm_val in enumerate(flat_ms):
            cand_names.append(f"flattau_m{int(fm_val)}")
            cand_vecs.append(s_mat[K_eb + f_i].float().clone())
        del gh, s_mat, s_glob, s_bkt, s_own, w_cur

    del h_fit, ic_fit, tc_fit, rp_fit

    C = len(cand_vecs)
    cand_mat = torch.stack(cand_vecs, dim=0)  # [C, V]
    tau_bits = torch.zeros((3, C), dtype=torch.float64, device=device)

    for c0 in range(0, n_val_loc, 1024):
        c1 = min(c0 + 1024, n_val_loc)
        raw_c = torch.mm(h_val[c0:c1].float(), wh_fp32.t())
        base_c = M.apply_logit_softcap(raw_c, sc_mode, cap)
        if has_hb:
            base_c = base_c + hb_fp32
        ic_c = ic_val[c0:c1]
        tc_c = tc_val[c0:c1]
        ev_c = even_val_mask[c0:c1]
        scales_c = cand_mat.index_select(1, ic_c)  # [C, M_c]
        for j in range(C):
            logits_j = base_c * scales_c[j].unsqueeze(-1)
            nll_vec = F.cross_entropy(logits_j, tc_c, reduction="none").double() / ln2
            tau_bits[0, j] += nll_vec.sum()
            tau_bits[1, j] += nll_vec[ev_c].sum()
            tau_bits[2, j] += nll_vec[~ev_c].sum()

    del h_val, ic_val, tc_val, rp_val, by_val

    if use_ddp and dist.is_initialized():
        dist.all_reduce(tau_bits, op=dist.ReduceOp.SUM)

    bpbs_full = [float(tau_bits[0, j].item() / bytes_full) for j in range(C)]
    bpbs_even = [float(tau_bits[1, j].item() / bytes_even) if bytes_even > 0.0 else bpbs_full[j] for j in range(C)]
    bpbs_odd = [float(tau_bits[2, j].item() / bytes_odd) if bytes_odd > 0.0 else bpbs_full[j] for j in range(C)]
    scores = {cand_names[j]: round(bpbs_full[j], 6) for j in range(C) if math.isfinite(bpbs_full[j])}

    base_bpb = bpbs_full[0]
    req_tau = 0.0 if smoke_mode else 1.2e-4
    tol_tau = 1e-3 if smoke_mode else 1.5e-5
    best_j = 0
    best_bpb = base_bpb
    for j in range(1, C):
        if (
            math.isfinite(bpbs_full[j])
            and bpbs_full[j] < best_bpb
            and bpbs_full[j] <= bpbs_full[0] - req_tau
            and bpbs_even[j] <= bpbs_even[0] + tol_tau
            and bpbs_odd[j] <= bpbs_odd[0] + tol_tau
        ):
            best_j = j
            best_bpb = bpbs_full[j]

    if best_j > 0:
        model.id_inv_tau.copy_(cand_mat[best_j])
    else:
        model.id_inv_tau.fill_(1.0)

    pre_rb_bpb = rb_scores.get("rb_none", base_bpb)
    return {
        "chosen": cand_names[best_j],
        "res_bias_chosen": rb_chosen,
        "res_bias_scores": rb_scores,
        "fit_rows": fit_rows_tot,
        "val_rows": val_rows_tot,
        "pre_cal_bpb": round(pre_rb_bpb, 6) if (pre_rb_bpb is not None and math.isfinite(pre_rb_bpb)) else None,
        "base_bpb": round(base_bpb, 6) if math.isfinite(base_bpb) else None,
        "best_bpb": round(best_bpb, 6) if math.isfinite(best_bpb) else None,
        "gain_bpb": round(pre_rb_bpb - best_bpb, 6) if (pre_rb_bpb is not None and math.isfinite(pre_rb_bpb) and math.isfinite(best_bpb)) else 0.0,
        "id_tau_min": round(float(model.id_inv_tau.min().item()), 4),
        "id_tau_max": round(float(model.id_inv_tau.max().item()), 4),
        "scores": scores,
    }


@torch.no_grad()
def verify_runner_causality(runner: M._M, ctok: M.CopyTikTok, seq_len: int) -> float:
    """In-run suffix-perturbation, EOS-injection causality & cross-length statelessness check (`nanotb/219` safe)."""
    T_full = min(int(seq_len), 1536)
    if T_full < 16:
        return 0.0
    g = torch.Generator(device="cpu").manual_seed(7171)
    V = int(ctok.vocab_size)
    worst = 0.0
    for T_chk in (T_full, max(16, T_full // 2 + 1)):
        x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
        if T_chk > 64:
            x[0, T_chk // 4] = int(ctok.eos_id)
        lx = runner.logits(x)
        for cut in (max(4, T_chk // 5), max(8, (T_chk * 2) // 3)):
            if cut >= T_chk - 1:
                continue
            y = x.clone()
            y[:, cut + 1 :] = torch.randint(0, max(2, V - 16), (1, T_chk - cut - 1), generator=g, dtype=torch.long)
            if cut + 3 < T_chk:
                y[0, cut + 2] = int(ctok.eos_id)
            ly = runner.logits(y)
            worst = max(worst, float((lx[:, : cut + 1].float() - ly[:, : cut + 1].float()).abs().max().item()))
        for T_other in (max(7, T_chk // 5 + 3), min(int(seq_len), T_chk + 131)):
            z = torch.randint(0, max(2, V - 16), (1, T_other), generator=g, dtype=torch.long)
            if T_other > 32:
                z[0, T_other // 3] = int(ctok.eos_id)
            _ = runner.logits(z)
        lx2 = runner.logits(x)
        worst = max(worst, float((lx.float() - lx2.float()).abs().max().item()))
    return worst


def _cleanup_retok_dir(path: str, rank: int):
    if rank == 0 and path and os.path.isdir(path):
        try:
            shutil.rmtree(path, ignore_errors=True)
        except Exception:
            pass
    if _jit_root and os.path.isdir(_jit_root):
        try:
            shutil.rmtree(_jit_root, ignore_errors=True)
        except Exception:
            pass


def _build_args_head_bias_np(
    toks_base,
    cats_base,
    offs_base: np.ndarray,
    holdout_set: set,
    vocab_size: int,
    mode: str = "jm",
    mass: float = 8.0,
) -> np.ndarray:
    """Computes `ArgsOnly-LSE0` `head_bias` strictly on non-holdout `/data/train` `<tool_args>` tokens (`cats in {6, 7}`)."""
    V = max(1, int(vocab_size))
    counts_v = np.zeros(V, dtype=np.float64)
    for d_i in range(len(offs_base)):
        if d_i in holdout_set:
            continue
        lo_d, hi_d = int(offs_base[d_i, 0]), int(offs_base[d_i, 1])
        if hi_d - lo_d <= 1:
            continue
        t_sl = np.asarray(toks_base[lo_d + 1 : hi_d], dtype=np.int64)
        c_sl = np.asarray(cats_base[lo_d + 1 : hi_d], dtype=np.uint8)
        m_args = (c_sl == 6) | (c_sl == 7)
        if bool(m_args.any()):
            counts_v += np.bincount(t_sl[m_args], minlength=V)[:V]

    tot = float(counts_v.sum())
    if tot < 1.0:
        for d_i in range(len(offs_base)):
            if d_i in holdout_set:
                continue
            lo_d, hi_d = int(offs_base[d_i, 0]), int(offs_base[d_i, 1])
            if hi_d - lo_d > 1:
                counts_v += np.bincount(np.asarray(toks_base[lo_d + 1 : hi_d], dtype=np.int64), minlength=V)[:V]
        tot = max(1.0, float(counts_v.sum()))

    m_kind = (mode or "jm").strip().lower()
    m_val = max(1e-6, float(mass))
    if m_kind in ("jm", "jm8", "jelinek_mercer"):
        q_args = counts_v / tot
        probs_v = (1.0 + m_val * float(V) * q_args) / ((1.0 + m_val) * float(V))
    elif m_kind in ("dirichlet", "dirichlet8"):
        probs_v = (counts_v + m_val) / (tot + m_val * float(V))
    else:
        raise ValueError(f"Unknown head_marginal_mode={mode!r}; expected 'jm' or 'dirichlet'")

    hb = np.log(np.maximum(probs_v, 1e-30))
    hb_max = float(hb.max())
    lse = hb_max + math.log(float(np.exp(hb - hb_max).sum()))
    return (hb - lse).astype(np.float32)

def _run_main():
    t_wall0 = T0
    args = parse()
    max_steps = int(args.max_steps)
    zero_step_mode = max_steps == 0
    fixed_step_mode = max_steps > 0
    smoke_mode = (0 <= max_steps <= 16) or bool(args.preflight_smoke)

    use_ddp = "RANK" in os.environ
    if use_ddp:
        if torch.cuda.is_available():
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=600))
        else:
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=600))
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    retok_tmp_dir = None
    loader = None
    meta_scanner = None
    extra_builder = None
    toks = None
    cats_mmap = None
    toks_base = None
    cats_base = None
    extra_toks_mmap = None
    extra_cats_mmap = None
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

        train_dir = resolve_train_split_dir(args.data)
        tok_src_path = M.resolve_tokenizer_path(out_dir=None, data_dir=train_dir)
        src_toks, src_offs = DP.load_source_tokens(train_dir)
        n_src_docs = int(len(src_offs))
        src_dec = DP.SourceDecoder(tok_src_path)

        # 1. Launch async `-I` isolated metadata scanner on rank 0 (overlapped with setup & early steps via `[meta-hotswap]`)
        meta_scanner = None
        repo_hints_src = []
        pre_hold_src = set()
        t_tok0 = time.perf_counter()
        ctok_pkl_path = os.path.join(args.out, "custom_tokenizer.pkl")
        tok_fit_err = [None]
        if rank == 0:
            try:
                meta_scanner = DP.AsyncMetadataScanner(train_dir, n_src_docs, timeout_s=args.meta_timeout_s)
                repo_hints_src = DP.extract_fast_repo_hints(src_toks, src_offs, src_dec)
                k_pool_src = 16 if smoke_mode else max(128, 2 * int(args.holdout_docs_total))
                pre_hold_src = DP.pick_pre_holdout_src_pool(
                    src_offs, repo_hints_src, k_pool=k_pool_src, seed=args.seed, seq_len=int(args.seq_len)
                )
                # 2. Fit `CopyTikTok` BPE strictly on `/data/train` and save `custom_tokenizer.pkl`
                os.makedirs(args.out, exist_ok=True)
                ctok = DP.fit_copy_tokenizer(
                    src_toks,
                    src_offs,
                    src_dec,
                    target_vocab=args.target_vocab,
                    fit_docs=64 if smoke_mode else args.tok_fit_docs,
                    seed=args.seed,
                    exclude_src_set=pre_hold_src,
                    slice_toks=args.tok_fit_slice_toks,
                    max_mb=4.0 if smoke_mode else args.tok_fit_max_mb,
                    tc_frac=args.tok_fit_tc_frac,
                )
                ctok.save(ctok_pkl_path)
            except Exception as exc:
                traceback.print_exc()
                tok_fit_err = [repr(exc)]
        if use_ddp:
            dist.broadcast_object_list(tok_fit_err, src=0)
        if tok_fit_err[0] is not None:
            raise RuntimeError(f"Rank-0 tokenizer setup failed: {tok_fit_err[0]}")
        if rank != 0:
            ctok = M.CopyTikTok.load_file(ctok_pkl_path)
        t_tok_fit = time.perf_counter() - t_tok0

        # 3. Build `Inkling2Mini` + `InklingZero1MuonH` + `ToolCallMTPAdapter` + Peak `(T_final, B_final)` OOM Preflight
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        s3_accum = max(1, int(args.stage3_accum))
        if (args.prog_3stage or args.prog_2stage) and T_final >= 512 and (max_steps < 0 or max_steps >= 6):
            T1 = max(128, T_final // 2)
            B1 = B_final * 2
            if bool(args.prog_3stage) and s3_accum > 1:
                stages = [
                    (T1, B1, 1, float(args.stage1_end)),
                    (T_final, B_final, 1, float(args.stage2_end)),
                    (T_final, B_final, s3_accum, 2.0),
                ]
            else:
                stages = [(T1, B1, 1, float(args.stage1_end)), (T_final, B_final, 1, 2.0)]
        else:
            stages = [(T_final, B_final, 1, 2.0)]
        max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _, _) in stages)

        mcfg = dict(
            M.DEFAULT_CFG,
            vocab=int(ctok.vocab_size),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            seq_len=T_final,
            hidden=int(args.hidden),
            inter=int(args.inter),
            heads=int(args.heads),
            kv_heads=int(args.kv_heads),
            head_dim=int(args.head_dim),
            swa_period=int(args.swa_period),
            full_attn_offset=int(args.full_attn_offset),
            sliding_window_size=int(args.sliding_window_size),
            d_rel=int(args.d_rel),
            rel_extent=int(args.rel_extent),
            use_fourier_attn=bool(args.use_fourier_attn),
            fourier_near=int(args.fourier_near),
            fourier_nfreq=int(args.fourier_nfreq),
            sconv_kernel_size=int(args.sconv_kernel_size),
            layers=int(args.layers),
            n_layers_per_attn_res_block=int(args.n_layers_per_attn_res_block),
            ar_reset_boundary=bool(args.ar_reset_boundary),
            mlp_gate_softcap=float(args.mlp_gate_softcap),
            mlp_up_softcap=float(args.mlp_up_softcap),
            logit_softcap_mode=str(args.logit_softcap_mode),
            softcap=float(args.softcap),
            loop_start=int(args.loop_start),
            loop_end=int(args.loop_end),
            loop_num_passes=int(args.loop_num_passes),
            checkpoint_loop=bool(args.checkpoint_loop),
            split_ckpt_loop=bool(args.split_ckpt_loop),
            emb_sqrtD=bool(args.emb_sqrtD),
            use_smear=bool(args.use_smear),
            smear_bias_init=float(args.smear_bias_init),
            smear_max=float(args.smear_max),
            use_holo=bool(args.use_holo),
            use_x0_mlp=bool(args.use_x0_mlp),
            use_hydra_mem=bool(args.use_hydra_mem),
            hydra_rows=int(args.hydra_rows),
            hydra_head_dim=int(args.hydra_head_dim),
            hydra_heads=int(args.hydra_heads),
            hydra_source0=bool(args.hydra_source0),
            use_hydra_out=bool(args.use_hydra_out),
            hydra_out_rows=int(args.hydra_out_rows),
            hydra_out_heads=int(args.hydra_out_heads),
            hydra_out_dim=int(args.hydra_out_dim),
            hydra_gate_init=float(args.hydra_gate_init),
            use_canon_ac=bool(args.use_canon_ac),
            use_canon_d=bool(args.use_canon_d),
            indep_head=bool(args.indep_head),
            use_subscale=bool(args.use_subscale),
            attn_subscale_init=float(args.attn_subscale_init),
            mlp_subscale_init=float(args.mlp_subscale_init),
            down_r=float(args.down_r),
            use_id_inv_tau=bool(args.use_id_inv_tau),
            qk_l2_clip_threshold=2.0 * math.sqrt(float(args.head_dim)),
            rel_l2_clip_threshold=2.0 * math.sqrt(float(args.d_rel)),
        )

        # Lockstep verification of custom CUDA ops across all DDP ranks BEFORE `torch.compile`
        canon_swiglu_ok = False
        if device.type == "cuda":
            ok_local, msg_local = M.verify_cuda_custom_ops(device)
            cs_t = torch.tensor([1 if ok_local else 0], dtype=torch.int64, device=device)
            if use_ddp:
                dist.all_reduce(cs_t, op=dist.ReduceOp.MIN)
            canon_swiglu_ok = bool(int(cs_t.item()) == 1)
            M.set_fused_canon_swiglu(canon_swiglu_ok)
            if not canon_swiglu_ok and rank == 0:
                print(f"[Inkling2Mini custom-op fallback] canon_swiglu disabled: {msg_local}", flush=True)
        else:
            M.set_fused_canon_swiglu(False)

        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)
        pcounts = model.param_counts()

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device) if (args.smem_ce and device.type == "cuda") else False
        if device.type == "cuda":
            sm_t = torch.tensor([1 if smem_ok else 0], dtype=torch.int64, device=device)
            if use_ddp:
                dist.all_reduce(sm_t, op=dist.ReduceOp.MIN)
            smem_ok = bool(int(sm_t.item()) == 1)
            if not smem_ok:
                CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None

        opt = OZ.InklingZero1MuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=bool(args.horizon_b2),
            mom_warm_steps=200,
            embed_wd=float(args.embed_wd),
            head_row_eq=float(args.head_row_eq),
            fast_gate_lr_mult=float(args.fast_gate_lr_mult),
        )
        if (args.compile and device.type == "cuda") or smoke_mode:
            opt.warmup_compiled_helpers()

        use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
        mtp_cap = min(int(args.mtp_cap), max_local_toks)
        if use_mtp:
            mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(args.seed)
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
                    mtp_params,
                    lr=0.0,
                    betas=(0.9, 0.98),
                    eps=1e-8,
                    weight_decay=0.01,
                    fused=torch.cuda.is_available() and device.type == "cuda",
                )

            mtp_opt = _make_mtp_opt()
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
        else:
            mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
            mtp_params = []

        ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        head_works = []

        # Run 1-step peak `(T_final, B_final)` synthetic forward+backward+step preflight BEFORE retokenization (`N1` CPU+GPU safe)
        t_pf0 = time.perf_counter()
        softcap_init = float(mcfg["softcap"])
        sc_mode_init = str(mcfg["logit_softcap_mode"])
        cap_params_init = CK.make_cap_params(softcap=softcap_init, head_cap_mode=sc_mode_init)
        if device.type == "cuda" or smoke_mode:
            bl_pf = max(1, B_final // world)
            T_pf = min(T_final, 256) if (device.type != "cuda" and T_final > 256) else T_final
            N_pf = bl_pf * T_pf
            for pf_attempt in range(2):
                pf_oom = 0
                try:
                    g_pf = torch.Generator(device=device).manual_seed(1234 + rank)
                    ids_pf = torch.randint(0, max(2, ctok.vocab_size - 16), (bl_pf, T_pf), generator=g_pf, device=device)
                    cu_pf, mx_pf = M.doc_boundaries(ids_pf, eos_id=ctok.eos_id)
                    tgt_pf = torch.roll(ids_pf, -1, dims=1).reshape(-1)
                    w_pf = torch.ones(N_pf, dtype=torch.float32, device=device)
                    w_pf[-1] = 0.0
                    ws_pf = torch.stack([
                        w_pf.sum(),
                        torch.tensor(float(min(mtp_cap, max(1, N_pf - 2))), device=device),
                        torch.tensor(float(min(mtp_cap, max(1, N_pf - 2))), device=device),
                    ])
                    ww_pf = dist.all_reduce(ws_pf, op=dist.ReduceOp.AVG, async_op=True) if (use_ddp and world > 1) else None
                    opt.zero_grads()
                    if mtp_flat_buf is not None:
                        mtp_flat_buf.zero_()
                    head_works.clear()
                    model.train()
                    h_pf = model.hidden(ids_pf.reshape(-1), cu_pf, mx_pf)
                    loss_pf = CK.FusedDenseBF16CE.apply(
                        h_pf, opt.head_act, tgt_pf, w_pf, w_pf,
                        ws_pf[0], ww_pf, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                        None, 0.0, True,
                        1.0, False, True, None, None, softcap_init, cap_params_init,
                    )
                    if use_mtp and N_pf >= 4:
                        k_pf = min(mtp_cap, N_pf - 2)
                        idx_pf = torch.arange(k_pf, device=device, dtype=torch.long)
                        w_sel_pf = torch.ones(k_pf, dtype=torch.float32, device=device)
                        W_det_pf = opt.head_act.detach()
                        z2_pf = mtp_mod.head2(
                            h_pf.index_select(0, idx_pf),
                            model.embed_tokens(tgt_pf.index_select(0, idx_pf)).detach(),
                        )
                        l2_pf = CK.FusedDenseBF16CE.apply(
                            z2_pf, W_det_pf, tgt_pf.index_select(0, idx_pf + 1), w_sel_pf, mtp_zero_amask[:k_pf],
                            ws_pf[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                            1.0, False, False, None, None, softcap_init, cap_params_init,
                        )
                        z3_pf = mtp_mod.head3(
                            h_pf.index_select(0, idx_pf),
                            model.embed_tokens(tgt_pf.index_select(0, idx_pf)).detach(),
                            model.embed_tokens(tgt_pf.index_select(0, idx_pf + 1)).detach(),
                        )
                        l3_pf = CK.FusedDenseBF16CE.apply(
                            z3_pf, W_det_pf, tgt_pf.index_select(0, idx_pf + 2), w_sel_pf, mtp_zero_amask[:k_pf],
                            ws_pf[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                            1.0, False, False, None, None, softcap_init, cap_params_init,
                        )
                        loss_pf = loss_pf + 0.1 * l2_pf + 0.05 * l3_pf
                    loss_pf.backward()
                    if use_mtp and use_ddp and world > 1:
                        dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG)
                    opt.step(0.0, 0.0, ce_ws.gW_fp32_pad, head_works, r_scale=1.0)
                    del ids_pf, cu_pf, tgt_pf, w_pf, h_pf, loss_pf
                except torch.cuda.OutOfMemoryError:
                    pf_oom = 1
                    head_works.clear()
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

                oom_t = torch.tensor([pf_oom], dtype=torch.int64, device=device)
                if use_ddp:
                    dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                if int(oom_t.item()) == 0:
                    break
                if pf_attempt == 0 and not bool(model.c.get("checkpoint_loop", False)):
                    model.c["checkpoint_loop"] = True
                    model.c["split_ckpt_loop"] = True
                    mcfg["checkpoint_loop"] = True
                    mcfg["split_ckpt_loop"] = True
                    if rank == 0:
                        print("[Inkling2Mini preflight] peak OOM caught; enabling split_ckpt_loop(3..15) fallback", flush=True)
                else:
                    raise RuntimeError("Peak (T_final, B_final) OOM even with split_ckpt_loop enabled")

            if device.type == "cuda":
                torch.cuda.synchronize()
            opt.promote_model_to_fp32()
            model.init_weights(args.seed)
            opt.reset_from_model()
            opt.zero_grads()
            if use_mtp:
                mtp_mod.init_weights(args.seed)
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
        t_preflight = time.perf_counter() - t_pf0

        # 4. Parallel retokenization + 10-category pre-tagging + zero-cost compile-away `DualSurface`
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
        surface_rows_saved = surface_rows.clone() if surface_rows is not None else None
        if surface_rows is not None:
            model.set_surface_rows(surface_rows, dual_head=bool(args.use_dual_head_surface))
            opt.reset_from_model()

        toks_base = toks
        cats_base = cats_mmap
        offs_base = offs
        args_blk_ps_base = DP.build_args_block_prefix_sum(cats_base)
        args_blk_ps = args_blk_ps_base

        # 5. Non-blocking metadata check (`0.0s` GPU stall!) + repo-disjoint holdout + JM8 Head-Marginal + Async Extra Builder
        def _slice_raw_meta(rm):
            if rm is None:
                return None
            if len(doc_indices) != n_src_docs:
                res_full, repos_full, insts_full = rm
                idx_np = np.asarray(doc_indices, dtype=np.int64)
                return (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
            return rm

        k_tot = min(8, max(4, len(offs_base) // 8)) if smoke_mode else min(int(args.holdout_docs_total), max(16, len(offs_base) // 12))
        pre_hold_retok = []
        repo_hints = []
        plan_err = None
        if rank == 0:
            try:
                if len(doc_indices) != n_src_docs:
                    repo_hints = [repo_hints_src[int(i)] for i in doc_indices]
                    pre_hold_retok = [new_i for new_i, src_i in enumerate(doc_indices) if int(src_i) in pre_hold_src]
                else:
                    repo_hints = repo_hints_src
                    pre_hold_retok = sorted(int(i) for i in pre_hold_src if 0 <= int(i) < len(offs_base))

                raw_meta, meta_s, meta_err, meta_done = (
                    meta_scanner.try_join(wait_s=0.10) if meta_scanner is not None else (None, 0.0, None, True)
                )
                prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = DP.compute_prompt_hashes_and_shards(
                    toks_base, offs_base, tagger, args.stratify_shards, args.seed + 1000
                )
                if meta_done and raw_meta is not None:
                    meta = _slice_raw_meta(raw_meta)
                    cal_docs = [
                        int(d) for d in DP.pick_unseen_holdout_docs(
                            offs_base, meta, prompt_hashes, k_tot, args.seed, T_final,
                            candidate_docs=(pre_hold_retok if pre_hold_retok else None), prefer_resolved=True,
                        )
                    ]
                    extra_excl = None
                    meta_pending = False
                else:
                    meta = (
                        (np.full(len(offs_base), -1, dtype=np.int8), repo_hints, [""] * len(offs_base))
                        if any(repo_hints)
                        else None
                    )
                    cal_docs = [
                        int(d) for d in DP.pick_unseen_holdout_docs(
                            offs_base, meta, prompt_hashes, k_tot, args.seed, T_final,
                            candidate_docs=(pre_hold_retok if pre_hold_retok else None), prefer_resolved=False,
                        )
                    ]
                    extra_excl = pre_hold_retok
                    meta_pending = not bool(meta_done)

                (
                    aux_cal_docs,
                    val_sel_docs,
                    train_excl_docs,
                    aux_slot_of_doc,
                    val_slot_of_doc,
                    n_aux_repos,
                    n_val_repos,
                ) = _build_repo_disjoint_holdout_plan(
                    cal_docs=cal_docs,
                    n_docs=len(offs_base),
                    meta=meta,
                    repo_hints=repo_hints,
                    prompt_hashes=prompt_hashes,
                    extra_excl_docs=extra_excl,
                )

                excl_set_init = set(train_excl_docs)
                non_hold = [
                    i for i in range(len(offs_base))
                    if i not in excl_set_init and (int(offs_base[i, 1]) - int(offs_base[i, 0])) >= 256
                ]
                if not non_hold:
                    non_hold = [i for i in range(len(offs_base)) if i not in excl_set_init and (int(offs_base[i, 1]) - int(offs_base[i, 0])) >= 16]
                rng_seen = np.random.default_rng((args.seed, 77711))
                n_seen = min(len(non_hold), 4 if smoke_mode else 16)
                seen_docs = sorted(int(x) for x in rng_seen.choice(non_hold, size=n_seen, replace=False)) if n_seen > 0 else []
                plan_pkg = (
                    meta, prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards,
                    cal_docs, aux_cal_docs, val_sel_docs, train_excl_docs,
                    aux_slot_of_doc, val_slot_of_doc, int(n_aux_repos), int(n_val_repos),
                    seen_docs, repo_hints, meta_s, meta_err, meta_pending, None,
                )
            except Exception as exc:
                traceback.print_exc()
                plan_pkg = (
                    None, None, None, None, 0, 1,
                    [], [], [], [], np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), 0, 0,
                    [], [], 0.0, None, False, repr(exc),
                )
        else:
            plan_pkg = None

        if use_ddp:
            obj = [plan_pkg]
            dist.broadcast_object_list(obj, src=0)
            plan_pkg = obj[0]
        (
            meta, prompt_hashes_base, sess_hashes_base, shard_of_base, n_prompts, eff_shards,
            cal_docs, aux_cal_docs, val_sel_docs, train_excl_docs,
            aux_slot_of_doc, val_slot_of_doc, n_aux_repos, n_val_repos,
            seen_docs, repo_hints, meta_s, meta_err, meta_pending, plan_err,
        ) = plan_pkg
        if plan_err is not None:
            raise RuntimeError(f"Rank-0 selection plan failed: {plan_err}")
        holdout_set = set(train_excl_docs)
        prompt_hashes = prompt_hashes_base
        sess_hashes = sess_hashes_base
        shard_of = shard_of_base

        def _collect_holdout_repo_hashes(h_docs):
            out_h = set()
            m_repos = meta[1] if (meta is not None and len(meta) >= 2) else None
            for d_i in h_docs:
                di = int(d_i)
                if m_repos is not None and 0 <= di < len(m_repos) and m_repos[di]:
                    out_h.add(EC.hash_repo_key(m_repos[di]))
                if repo_hints and 0 <= di < len(repo_hints) and repo_hints[di]:
                    out_h.add(EC.hash_repo_key(repo_hints[di]))
            return out_h

        holdout_repo_hashes = _collect_holdout_repo_hashes(holdout_set)

        # 5a. Non-holdout `JM8 ArgsOnly-LSE0` `head_bias` (`0` trainable params / `0` step overhead)
        has_head_bias = False
        if bool(args.use_head_marginal) and len(offs_base) >= 2:
            hb_vec = torch.zeros(ctok.vocab_size, dtype=torch.float32, device=device)
            hb_ok = [True, None]
            if rank == 0:
                try:
                    hb_np = _build_args_head_bias_np(
                        toks_base,
                        cats_base,
                        offs_base,
                        holdout_set,
                        ctok.vocab_size,
                        mode=str(args.head_marginal_mode),
                        mass=float(args.head_marginal_mass),
                    )
                    hb_vec.copy_(torch.from_numpy(hb_np).to(device=device))
                except Exception as exc:
                    traceback.print_exc()
                    hb_ok = [False, repr(exc)]
            if use_ddp:
                dist.broadcast_object_list(hb_ok, src=0)
            if not hb_ok[0]:
                raise RuntimeError(f"Rank-0 head_marginal init failed: {hb_ok[1]}")
            if use_ddp and world > 1:
                dist.broadcast(hb_vec, src=0)
            model.head_bias.copy_(hb_vec)
            has_head_bias = bool((model.head_bias.abs().max() > 0).item())

        # 5b. Optional `Directed +1 Positive-PMI SVD` Lexical Init strictly on non-holdout `/data/train`
        pmi_width = 0
        t_pmi0 = time.perf_counter()
        if bool(args.use_pmi_init) and len(offs_base) >= 4:
            if rank == 0:
                try:
                    r_pmi = int(args.pmi_rank) if int(args.pmi_rank) > 0 else max(8, min(64, int(mcfg["hidden"]) // 16))
                    n_pmi_pairs = 65536 if smoke_mode else int(args.pmi_pairs)
                    p_left, p_right = LEX.sample_non_holdout_pairs(toks_base, offs_base, holdout_set, n_pmi_pairs, args.seed)
                    if p_left.numel() >= 64:
                        uv_pmi = LEX.fit_pmi_factors(p_left, p_right, ctok.vocab_size, r_pmi, seed=args.seed)
                        pmi_width = LEX.install_pmi_init(
                            model.embed.weight.data,
                            model.lm_head.weight.data,
                            uv_pmi,
                            special_ids=ctok.special_tokens.values(),
                            seed=args.seed,
                        )
                except Exception:
                    traceback.print_exc()
                    pmi_width = -1
            if use_ddp and world > 1:
                pw_t = torch.tensor([pmi_width], dtype=torch.int64, device=device)
                dist.broadcast(pw_t, src=0)
                pmi_width = int(pw_t.item())
                if pmi_width > 0:
                    dist.broadcast(model.embed.weight.data, src=0)
                    dist.broadcast(model.lm_head.weight.data, src=0)
            if pmi_width < 0:
                raise RuntimeError("Rank-0 PMI initialization failed")
            if pmi_width > 0:
                if model.surface_rows is not None:
                    LEX.zero_non_owner_(model.embed.weight, model.surface_rows)
                if model.head_surface_rows is not None:
                    LEX.zero_non_owner_(model.lm_head.weight, model.head_surface_rows)
                model.mark_weights_dirty()
                opt.reset_from_model()
        t_pmi_s = time.perf_counter() - t_pmi0

        # 5c. Launch Rank-0 `AsyncExtraCuratedBuilder` (`0.0s` GPU stall, strictly `/data/train/extra/`, `dev_access == 0`)
        extra_pending = False
        extra_active = False
        extra_mix_on = False
        extra_rel_offs = None
        extra_tiers = None
        extra_repo_hashes = None
        extra_stats_cur = None
        est_wall_for_extra = float(args.target_train_wall if args.target_train_wall > 0 else 3600.0)
        est_toks_before_extra_end = float(args.extra_end_frac) * max(1.0, est_wall_for_extra - 90.0) * 600000.0
        est_min_prim_toks = float(args.extra_min_primary_epochs) * max(1.0, float(args.tier_a_frac) * float(len(toks_base)))
        can_reach_extra_ep = (
            bool(args.extra_smoke_test)
            or (float(args.extra_min_primary_epochs) <= 0.0)
            or (est_toks_before_extra_end >= est_min_prim_toks)
        )
        want_extra = (int(args.use_extra_data) > 0) and (not smoke_mode or bool(args.extra_smoke_test)) and can_reach_extra_ep
        if want_extra:
            ext_start_ok = [False]
            if rank == 0:
                try:
                    prim_repo_hashes = set()
                    m_res = meta[0] if (meta is not None and len(meta) >= 2) else None
                    m_repos = meta[1] if (meta is not None and len(meta) >= 2) else None
                    for di in range(len(offs_base)):
                        if di in holdout_set:
                            continue
                        if m_repos is not None and di < len(m_repos) and m_repos[di]:
                            if m_res is None or int(m_res[di]) != 0:
                                prim_repo_hashes.add(EC.hash_repo_key(m_repos[di]))
                        elif repo_hints and di < len(repo_hints) and repo_hints[di]:
                            prim_repo_hashes.add(EC.hash_repo_key(repo_hints[di]))
                    extra_builder = EC.AsyncExtraCuratedBuilder(
                        train_split_dir=train_dir,
                        tok_pkl_path=ctok_pkl_path,
                        prefer_tmp_dir=retok_tmp_dir,
                        fallback_dir=args.out,
                        target_train_wall=float(args.target_train_wall if args.target_train_wall > 0 else 3600.0),
                        max_toks=int(args.extra_max_toks),
                        smoke_small=smoke_mode,
                        mode=int(args.use_extra_data),
                        holdout_hashes=holdout_repo_hashes,
                        primary_repo_hashes=prim_repo_hashes,
                    )
                    ext_start_ok = [extra_builder._proc is not None and extra_builder.error is None]
                except Exception as exc:
                    print(f"[extra-builder warn] launch skipped: {exc!r}", flush=True)
                    ext_start_ok = [False]
            if use_ddp:
                dist.broadcast_object_list(ext_start_ok, src=0)
            extra_pending = bool(ext_start_ok[0])

        p_inc_base, repo_ids_base, sel_stats = DP.compute_selection_plan(
            offs_base, meta, prompt_hashes_base, holdout_set,
            T=T_final,
            one_win_per_sess=bool(args.one_win_per_sess),
            tier_a_frac=float(args.tier_a_frac),
            repo_alpha=float(args.repo_alpha),
            res0_rel=float(args.res0_rel),
            dup_rel=float(args.dup_rel),
        )
        p_inc = p_inc_base
        repo_ids = repo_ids_base
        resampler = DP.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        visit_windows = model.get_visit_windows()

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return DP.pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess),
                ctx_warmup=cw,
                epoch=ep,
                layer_windows=visit_windows,
                args_blk_ps=args_blk_ps,
                args_win_pow=float(args.args_win_pow),
            )

        epoch_cache = {}
        for (T_s, _, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        aux_cal_wins_my = shard_windows_lpt(build_eval_windows(aux_cal_docs, offs_base, cats_base, T_final, smoke_mode=smoke_mode), rank, world)
        val_sel_wins_my = shard_windows_lpt(build_eval_windows(val_sel_docs, offs_base, cats_base, T_final, smoke_mode=smoke_mode), rank, world)
        seen_wins_my = shard_windows_lpt(build_eval_windows(seen_docs, offs_base, cats_base, T_final, smoke_mode=smoke_mode), rank, world)

        # 6. Role-weighted 10-category LUTs + HomoConj-CE + MTP schedules + Hyperball/AdamW LRs
        w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.42], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, 0.42], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)

        base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(args.lr_mult)
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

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
            batches_or_single, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float,
            b2_cd_cur: float = 0.0, t_frac_cur: float = 0.0, batch_mult: float = 1.0,
            head_drop_p: float = 0.0, wd_emb_scale: float = 1.0, r_scale: float = 1.0,
        ):
            if isinstance(batches_or_single[0], torch.Tensor):
                batches_list = [batches_or_single]
            else:
                batches_list = list(batches_or_single)
            n_mb = max(1, len(batches_list))
            grad_scale = 1.0 / float(n_mb)
            softcap_cur = float(model.c.get("softcap", 30.0))
            sc_mode_cur = str(model.c.get("logit_softcap_mode", "asym23"))
            cap_params_cur = CK.make_cap_params(softcap=softcap_cur, head_cap_mode=sc_mode_cur)

            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur = compute_aux_schedules(t_frac_cur)
            mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )

            opt.zero_grads()
            if mtp_flat_buf is not None:
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()

            loss_main_acc = None
            for mb_i, batch_tuple in enumerate(batches_list):
                is_last_mb = mb_i == n_mb - 1
                ids, cu, mx, _pos_ids, _doc_keep, tgt, cat_tgt, valid = batch_tuple
                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf

                if beta_conj_cur > 0.0:
                    raw_phi = phi_lut_gpu.index_select(0, tgt)
                    use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                    conj_tgt = torch.where(use_conj, raw_phi, -1)
                else:
                    conj_tgt = None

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

                h = model.hidden(ids, cu, mx)
                if head_drop_p > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_p, training=True)

                hb_cur = model.head_bias if has_head_bias else None
                loss_mb = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True,
                    grad_scale, (mb_i > 0), is_last_mb,
                    model.head_surface_rows, hb_cur, softcap_cur, cap_params_cur,
                )
                loss_main_acc = loss_mb.detach() if loss_main_acc is None else (loss_main_acc + loss_mb.detach())

                total_loss = loss_mb
                if mtp_active:
                    W_det = opt.head_act.detach()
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
                            grad_scale, False, False,
                            None, hb_cur, softcap_cur, cap_params_cur,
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
                            grad_scale, False, False,
                            None, hb_cur, softcap_cur, cap_params_cur,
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

            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, b2_cd_frac=b2_cd_cur, batch_mult=batch_mult,
                wd_emb_scale=wd_emb_scale, r_scale=r_scale,
            )

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    mtp_wd = mtp_opt.defaults["weight_decay"] * (mtp_lr / max(1e-12, peak_mtp_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                        grp["weight_decay"] = mtp_wd
                    mtp_opt.step()

            return loss_main_acc, st

        # 7. Compute trunk training wall budget from line-1 `T0` (`N5` immune, leaving `post_reserve_s` for SWA/PEMA + Newton + save)
        raw_budget_s = float(clock.budget_seconds())
        if math.isfinite(raw_budget_s):
            safe_judge_cap = max(0.5 if smoke_mode else 60.0, raw_budget_s - 220.0)
        else:
            safe_judge_cap = max(0.5 if smoke_mode else 60.0, float(args.undeclared_wall_cap))
        post_res = 0.2 if smoke_mode else float(args.post_reserve_s)
        wall_so_far = time.perf_counter() - t_wall0
        tw_t = torch.tensor([wall_so_far], dtype=torch.float64, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_so_far = float(tw_t.item())

        if args.target_train_wall > 0.0:
            hard_stop_wall = min(safe_judge_cap, float(args.target_train_wall))
        else:
            hard_stop_wall = safe_judge_cap
        trunk_budget_s = max(0.05 if smoke_mode else 15.0, hard_stop_wall - wall_so_far - post_res)

        cur_stage_idx = 0
        cur_T, cur_B, cur_accum, cur_end_frac = stages[0]
        base_bt = float(max(1, cur_T * cur_B * cur_accum))
        cur_batch_mult = 1.0
        first_batch = None
        if not zero_step_mode:
            loader = DP.StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=0, start_frac=0.0,
            )
            first_batch = loader.next(device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()
        clock.init(args.out)

        arch_tag = "Inkling2Mini1P_Wide12_HoloCRT_QMC"
        if rank == 0:
            print(
                f"[{arch_tag} setup] setup_wall={wall_so_far:.1f}s (tok_fit={t_tok_fit:.1f}s preflight={t_preflight:.1f}s "
                f"retok={retok_stats['retok_s']:.1f}s pretag={pretag_s:.1f}s pmi={t_pmi_s:.2f}s(w={pmi_width}) "
                f"meta={meta_s:.1f}s pending={meta_pending} err={meta_err} extra_pending={extra_pending} "
                f"dual_surf={model.head_surface_rows is not None} head_marg={args.head_marginal_mode}:{has_head_bias} "
                f"sc_mode={mcfg['logit_softcap_mode']} subscale={mcfg['use_subscale']} "
                f"holo={mcfg['use_holo']} x0_mlp={mcfg['use_x0_mlp']} hydra_out={mcfg['use_hydra_out']} "
                f"canon=({mcfg['use_canon_ac']},{mcfg['use_canon_d']}:{canon_swiglu_ok}) fourier={mcfg['use_fourier_attn']} "
                f"ar_reset={mcfg['ar_reset_boundary']} win_pow={args.args_win_pow} ckpt={mcfg['checkpoint_loop']}) "
                f"params=(tot={pcounts['total_params']/1e6:.1f}M non_emb={pcounts['non_embed_params']/1e6:.1f}M) "
                f"V={ctok.vocab_size} smem_ce={smem_ok} trunk_budget={trunk_budget_s:.1f}s hard_stop={hard_stop_wall:.1f}s "
                f"stages={stages} cal=(aux={len(aux_cal_docs)}/{n_aux_repos}r, val={len(val_sel_docs)}/{n_val_repos}r, excl={len(holdout_set)})",
                flush=True,
            )

        t_loop0 = time.perf_counter()
        step = 0
        stage_steps = 0
        stage_tokens = 0
        loader_steps = 0
        stage_start_s = 0.0
        total_tokens = 0
        prim_tokens_seen = 0.0
        stage_log = []
        milestone_evals = []
        curve_path = os.path.join(args.out, "train_curve.jsonl")
        curve_fp = open(curve_path, "w", encoding="utf-8") if rank == 0 else None
        ctrl_t = torch.zeros(4, dtype=torch.float64, device=device)
        elapsed_loop = 0.0
        avg_dt = 0.14
        last_sync_step = 0
        last_sync_s = 0.0
        drop_init = float(args.embed_drop_p)
        head_drop_init = float(args.head_drop_p)
        loss_ema = None
        lr_spike_damp = 1.0
        rollbacks_done = 0
        model.train()

        def _rebuild_sampling_plan(use_extra_now: bool):
            nonlocal p_inc, repo_ids, resampler, extra_stats_cur
            if extra_active and extra_tiers is not None and extra_repo_hashes is not None:
                if use_extra_now:
                    f_t0 = max(0.0, float(args.extra_w_t0))
                    f_t1 = max(0.0, float(args.extra_w_t1))
                    f_b = max(0.05, 1.0 - f_t0 - f_t1)
                else:
                    f_b, f_t0, f_t1 = 1.0, 0.0, 0.0
                p_inc, repo_ids, extra_stats_cur = EC.compute_tiered_extra_plan(
                    offs_all=offs,
                    N_base=len(offs_base),
                    p_base=p_inc_base,
                    repo_ids_base=repo_ids_base,
                    extra_tiers=extra_tiers,
                    extra_repo_hashes=extra_repo_hashes,
                    holdout_set=holdout_set,
                    T=T_final,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    f_base=f_b,
                    f_t0=f_t0,
                    f_t1=f_t1,
                    repo_alpha=float(args.repo_alpha),
                    holdout_repo_hashes=holdout_repo_hashes,
                )
            else:
                p_inc = p_inc_base
                repo_ids = repo_ids_base
            resampler = DP.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        def _apply_meta_hotswap(wait_s: float = 0.0, restart_loader: bool = True):
            nonlocal meta, cal_docs, aux_cal_docs, val_sel_docs, train_excl_docs, aux_slot_of_doc, val_slot_of_doc
            nonlocal n_aux_repos, n_val_repos, holdout_set, holdout_repo_hashes, p_inc_base, repo_ids_base, sel_stats
            nonlocal aux_cal_wins_my, val_sel_wins_my, meta_s, meta_err, meta_pending, loader, loader_steps
            if not meta_pending:
                return
            ep_hs, frac_hs = (0, 0.0)
            if loader is not None:
                ep_hs, frac_hs = loader.cursor_state(loader_steps)
                loader.stop()
                loader = None

            hs_pkg = None
            if rank == 0:
                try:
                    raw_m, ms_now, merr_now, mdone_now = (
                        meta_scanner.try_join(wait_s=wait_s) if meta_scanner is not None else (None, meta_s, meta_err, True)
                    )
                    if mdone_now and raw_m is not None:
                        m_sliced = _slice_raw_meta(raw_m)
                        c_new = [
                            int(d) for d in DP.pick_unseen_holdout_docs(
                                offs_base, m_sliced, prompt_hashes_base, k_tot, args.seed, T_final,
                                candidate_docs=(pre_hold_retok if pre_hold_retok else None), prefer_resolved=True,
                            )
                        ]
                        (
                            aux_new,
                            val_new,
                            excl_new,
                            aux_sl_new,
                            val_sl_new,
                            na_new,
                            nv_new,
                        ) = _build_repo_disjoint_holdout_plan(
                            cal_docs=c_new,
                            n_docs=len(offs_base),
                            meta=m_sliced,
                            repo_hints=repo_hints,
                            prompt_hashes=prompt_hashes_base,
                            extra_excl_docs=None,
                        )
                        hs_pkg = (
                            True, True, m_sliced, c_new,
                            aux_new, val_new, excl_new, aux_sl_new, val_sl_new, int(na_new), int(nv_new),
                            ms_now, merr_now,
                        )
                    else:
                        hs_pkg = (bool(mdone_now), False, None, None, None, None, None, None, None, 0, 0, ms_now, merr_now)
                except Exception as exc:
                    traceback.print_exc()
                    hs_pkg = (True, False, None, None, None, None, None, None, None, 0, 0, meta_s, repr(exc))
            if use_ddp:
                obj_hs = [hs_pkg]
                dist.broadcast_object_list(obj_hs, src=0)
                hs_pkg = obj_hs[0]
            (
                done_hs, ok_hs, m_new, c_new,
                aux_new, val_new, excl_new, aux_sl_new, val_sl_new, na_new, nv_new,
                ms_now, merr_now,
            ) = hs_pkg
            meta_s, meta_err = ms_now, merr_now
            if done_hs:
                meta_pending = False
            if ok_hs:
                meta = m_new
                cal_docs = c_new
                aux_cal_docs = aux_new
                val_sel_docs = val_new
                train_excl_docs = excl_new
                aux_slot_of_doc = aux_sl_new
                val_slot_of_doc = val_sl_new
                n_aux_repos = int(na_new)
                n_val_repos = int(nv_new)
                holdout_set = set(train_excl_docs)
                holdout_repo_hashes = _collect_holdout_repo_hashes(holdout_set)
                p_inc_base, repo_ids_base, sel_stats = DP.compute_selection_plan(
                    offs_base, meta, prompt_hashes_base, holdout_set,
                    T=T_final,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=float(args.tier_a_frac),
                    repo_alpha=float(args.repo_alpha),
                    res0_rel=float(args.res0_rel),
                    dup_rel=float(args.dup_rel),
                )
                _rebuild_sampling_plan(use_extra_now=extra_mix_on)
                epoch_cache.clear()
                aux_cal_wins_my = shard_windows_lpt(
                    build_eval_windows(aux_cal_docs, offs_base, cats_base, T_final, smoke_mode=smoke_mode), rank, world
                )
                val_sel_wins_my = shard_windows_lpt(
                    build_eval_windows(val_sel_docs, offs_base, cats_base, T_final, smoke_mode=smoke_mode), rank, world
                )
                if rank == 0:
                    print(
                        f"[{arch_tag} meta-hotswap] step={step} meta_s={meta_s:.1f}s "
                        f"cal=(aux={len(aux_cal_docs)}/{n_aux_repos}r, val={len(val_sel_docs)}/{n_val_repos}r, excl={len(holdout_set)}) "
                        f"sel={sel_stats}",
                        flush=True,
                    )
            if restart_loader and not zero_step_mode:
                loader = DP.StageLoader(
                    toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=ep_hs, start_frac=frac_hs,
                )
                loader_steps = 0

        def _apply_extra_hotswap(t_frac_sync: float):
            nonlocal extra_pending, extra_active, extra_mix_on, extra_toks_mmap, extra_cats_mmap
            nonlocal extra_rel_offs, extra_tiers, extra_repo_hashes, args_blk_ps
            nonlocal toks, cats_mmap, offs, shard_of, sess_hashes, loader, loader_steps
            if not extra_pending:
                return
            ep_ex, frac_ex = (0, 0.0)
            if loader is not None:
                ep_ex, frac_ex = loader.cursor_state(loader_steps)
                loader.stop()
                loader = None

            ext_pkg = None
            if rank == 0:
                try:
                    ext_res, ext_s, ext_err = (
                        extra_builder.try_join(max_wait_s=0.20)
                        if extra_builder is not None
                        else (None, 0.0, "no_builder")
                    )
                    done_ex = (ext_res is not None) or (ext_err != "running")
                    ext_pkg = (bool(done_ex), ext_res, float(ext_s), ext_err)
                except Exception as exc:
                    traceback.print_exc()
                    ext_pkg = (True, None, 0.0, repr(exc))
            if use_ddp:
                obj_ex = [ext_pkg]
                dist.broadcast_object_list(obj_ex, src=0)
                ext_pkg = obj_ex[0]
            done_ex, ext_res, ext_s, ext_err = ext_pkg
            if done_ex:
                extra_pending = False

            can_open = (
                done_ex
                and isinstance(ext_res, dict)
                and bool(ext_res.get("ok"))
                and int(ext_res.get("total_docs", 0)) > 0
                and int(ext_res.get("total_toks", 0)) > 0
            )
            local_ok = 0
            if can_open:
                try:
                    u16_p = str(ext_res["u16_path"])
                    u8_p = str(ext_res["u8_path"])
                    m_p = str(ext_res["meta_path"])
                    if os.path.isfile(u16_p) and os.path.isfile(u8_p) and os.path.isfile(m_p):
                        local_ok = 1
                except Exception:
                    local_ok = 0
            ok_t = torch.tensor([local_ok], dtype=torch.int64, device=device)
            if use_ddp:
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
            if int(ok_t.item()) == 1:
                n_ext_toks = int(ext_res["total_toks"])
                extra_toks_mmap = np.memmap(ext_res["u16_path"], dtype=np.uint16, mode="r", shape=(n_ext_toks,))
                extra_cats_mmap = np.memmap(ext_res["u8_path"], dtype=np.uint8, mode="r", shape=(n_ext_toks,))
                m_npz = np.load(ext_res["meta_path"])
                extra_rel_offs = np.asarray(m_npz["rel_offs"], dtype=np.int64)
                ext_ph = np.asarray(m_npz["prompt_hashes"], dtype=np.uint64)
                ext_sh = np.asarray(m_npz["sess_hashes"], dtype=np.uint64)
                extra_repo_hashes = np.asarray(m_npz["repo_hashes"], dtype=np.int64)
                extra_tiers = np.asarray(m_npz["tiers"], dtype=np.int8)

                toks = EC.DualCorpusView(toks_base, extra_toks_mmap)
                cats_mmap = EC.DualCorpusView(cats_base, extra_cats_mmap)
                args_blk_ps = DP.build_args_block_prefix_sum(cats_mmap)
                offs = np.vstack([offs_base, extra_rel_offs + int(len(toks_base))])
                ext_shards = (ext_ph % np.uint64(max(1, eff_shards))).astype(shard_of_base.dtype)
                shard_of = np.concatenate([shard_of_base, ext_shards])
                sess_hashes = np.concatenate([sess_hashes_base, ext_sh])
                extra_active = True
                prim_ep_target = max(1.0, float(sel_stats.get("exp_kept_toks", len(toks_base))))
                prim_ep_now = prim_tokens_seen / prim_ep_target
                extra_mix_on = bool(
                    (t_frac_sync < float(args.extra_end_frac))
                    and (bool(args.extra_smoke_test) or prim_ep_now >= float(args.extra_min_primary_epochs))
                )
                _rebuild_sampling_plan(use_extra_now=extra_mix_on)
                epoch_cache.clear()
                if rank == 0:
                    print(
                        f"[{arch_tag} extra-hotswap] step={step} build_s={ext_s:.1f}s prim_ep={prim_ep_now:.3f} "
                        f"mix_on={extra_mix_on} docs={ext_res['total_docs']} toks={n_ext_toks/1e6:.1f}M mix={extra_stats_cur}",
                        flush=True,
                    )
            elif done_ex and rank == 0:
                print(f"[{arch_tag} extra-hotswap skipped] step={step} err={ext_err}", flush=True)

            if not zero_step_mode:
                loader = DP.StageLoader(
                    toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=ep_ex, start_frac=frac_ex,
                )
                loader_steps = 0

        def _enable_extra_mix():
            nonlocal extra_mix_on, loader, loader_steps
            if (not extra_active) or extra_mix_on:
                return
            ep_on, frac_on = (0, 0.0)
            if loader is not None:
                ep_on, frac_on = loader.cursor_state(loader_steps)
                loader.stop()
                loader = None
            extra_mix_on = True
            _rebuild_sampling_plan(use_extra_now=True)
            epoch_cache.clear()
            loader = DP.StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=ep_on, start_frac=frac_on,
            )
            loader_steps = 0
            if rank == 0:
                print(f"[{arch_tag} primary->extra] step={step} mix={extra_stats_cur}", flush=True)

        def _switch_to_primary_only():
            nonlocal extra_mix_on, loader, loader_steps
            if not extra_mix_on:
                return
            ep_pr, frac_pr = (0, 0.0)
            if loader is not None:
                ep_pr, frac_pr = loader.cursor_state(loader_steps)
                loader.stop()
                loader = None
            extra_mix_on = False
            _rebuild_sampling_plan(use_extra_now=False)
            epoch_cache.clear()
            loader = DP.StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=ep_pr, start_frac=frac_pr,
            )
            loader_steps = 0
            if rank == 0:
                print(f"[{arch_tag} extra->primary] step={step} mix={extra_stats_cur}", flush=True)

        try:
            while not zero_step_mode:
                step += 1
                stage_steps += 1
                loader_steps += cur_accum
                step_toks = cur_B * cur_T * cur_accum
                total_tokens += step_toks
                stage_tokens += step_toks
                prim_share = (
                    max(0.05, 1.0 - max(0.0, float(args.extra_w_t0)) - max(0.0, float(args.extra_w_t1)))
                    if extra_mix_on
                    else 1.0
                )
                prim_tokens_seen += float(step_toks) * prim_share
                batches_cur = []
                for mb_i in range(cur_accum):
                    if step == 1 and mb_i == 0:
                        batches_cur.append(first_batch)
                        first_batch = None
                    else:
                        batches_cur.append(loader.next(device))

                clock.start()
                est_s = last_sync_s + (step - 1 - last_sync_step) * avg_dt
                wall_frac_sched = min(1.0, est_s / max(1.0, trunk_budget_s))
                if fixed_step_mode:
                    t_frac_sched = step_clock_frac((step - 0.5) / float(max(1, max_steps)))
                else:
                    t_frac_sched = wall_frac_sched

                lr_cur, af_cur, mom_cd_cur, b2_cd_cur, cd_prog = clock_wsd_schedule(
                    step=step,
                    t_frac=t_frac_sched,
                    peak_lr=peak_lr,
                    warmup_steps=args.warmup_steps,
                    wsd_decay=args.wsd_decay,
                    cd_power=args.cd_power,
                    min_lr_frac=args.min_lr_frac,
                    anneal_start=args.anneal_start,
                    anneal_min=anneal_min,
                    mom_cooldown=bool(args.mom_cooldown),
                    cd_beta2=bool(args.cd_beta2),
                    batch_mult=cur_batch_mult,
                    stage_steps=stage_steps,
                    crit_batch_exp=args.crit_batch_exp,
                    sde_ramp_steps=args.sde_ramp_steps,
                )
                lr_cur = lr_cur * lr_spike_damp
                drop_scale = max(0.0, 1.0 - cd_prog)
                model.drop_p = drop_init * drop_scale
                head_drop_cur = head_drop_init * drop_scale
                adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
                if int(args.wd_emb_anneal) == 2:
                    wd_emb_cur = max(0.0, 1.0 - cd_prog)
                elif int(args.wd_emb_anneal) == 1:
                    wd_emb_cur = lr_cur / max(1e-12, peak_lr)
                else:
                    wd_emb_cur = 1.0
                r_scale_cur = 1.0 - (1.0 - float(args.fball_final_scale)) * cd_prog

                loss, st = run_step(
                    batches_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur,
                    b2_cd_cur=b2_cd_cur, t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult,
                    head_drop_p=head_drop_cur, wd_emb_scale=wd_emb_cur, r_scale=r_scale_cur,
                )

                if float(args.pema_gamma) > 0.0 and t_frac_sched >= float(args.pema_start):
                    pema_int = 1 if smoke_mode else max(1, int(args.pema_every))
                    if (opt.pema_n == 0) or (step % pema_int == 0):
                        opt.update_pema(
                            gamma=float(args.pema_gamma),
                            t_cur=float(total_tokens) / 1e9,
                            reorigin=True,
                        )

                if bool(args.use_swa) and t_frac_sched >= float(args.swa_start):
                    swa_int = 1 if smoke_mode else max(1, int(args.swa_every))
                    want_late = t_frac_sched >= float(args.swa_late_start)
                    if (opt.swa_n == 0) or (want_late and opt.swa_late_n == 0) or (step % swa_int == 0):
                        opt.update_swa(update_late=want_late)

                go = clock.stop()

                near_boundary = (
                    step <= 4
                    or (step % 8 == 0)
                    or (fixed_step_mode and step >= max_steps)
                    or (args.eval_every_steps > 0 and step % int(args.eval_every_steps) == 0)
                    or (cur_stage_idx + 1 < len(stages) and t_frac_sched >= cur_end_frac - 0.025)
                    or (extra_mix_on and t_frac_sched >= float(args.extra_end_frac) - 0.025)
                    or (elapsed_loop >= max(0.0, trunk_budget_s - 30.0))
                )
                stop_now = False
                if near_boundary:
                    loss_val = float(loss.item())
                    spike_local = int(
                        (not math.isfinite(loss_val))
                        or (
                            step > 80
                            and loss_ema is not None
                            and opt._rollback_snap is not None
                            and rollbacks_done < 3
                            and loss_val > max(loss_ema * 2.5, loss_ema + 2.5)
                        )
                    )
                    spike_t = torch.tensor([spike_local], dtype=torch.int64, device=device)
                    if use_ddp:
                        dist.all_reduce(spike_t, op=dist.ReduceOp.MAX)
                    if int(spike_t.item()) > 0 and opt._rollback_snap is not None and rollbacks_done < 3:
                        opt.restore_rollback_snapshot()
                        rollbacks_done += 1
                        lr_spike_damp *= 0.80
                        if rank == 0:
                            print(
                                f"[{arch_tag} rollback] step={step} loss={loss_val:.4f} ema={loss_ema} "
                                f"rollbacks={rollbacks_done} lr_damp={lr_spike_damp:.3f}",
                                flush=True,
                            )
                    elif math.isfinite(loss_val):
                        loss_ema = loss_val if loss_ema is None else (0.92 * loss_ema + 0.08 * loss_val)
                        if step >= 50 and (step % 104 == 0):
                            opt.capture_rollback_snapshot()

                    if rank == 0:
                        try:
                            el_r0 = max(0.0, time.perf_counter() - t_loop0)
                            cap_hit_r0 = el_r0 >= trunk_budget_s
                            if cap_hit_r0 and fixed_step_mode and step < max_steps:
                                print(
                                    f"[{arch_tag} warn] trunk_budget_s={trunk_budget_s:.1f}s reached at step={step}/{max_steps} "
                                    f"(el_r0={el_r0:.1f}s); stopping cleanly before judge cap",
                                    flush=True,
                                )
                            stop_r0 = (not go) or cap_hit_r0 or (fixed_step_mode and step >= max_steps)
                            meta_rdy_r0 = meta_pending and meta_scanner is not None and meta_scanner.ready() and not stop_r0
                            ext_rdy_r0 = (
                                extra_pending
                                and extra_builder is not None
                                and (
                                    (extra_builder._proc is not None and extra_builder._proc.poll() is not None)
                                    or (extra_builder._proc is None)
                                )
                                and not stop_r0
                            )
                            ctrl_t[0] = el_r0
                            ctrl_t[1] = 1.0 if meta_rdy_r0 else 0.0
                            ctrl_t[2] = 1.0 if ext_rdy_r0 else 0.0
                            ctrl_t[3] = 1.0 if stop_r0 else 0.0
                        except Exception:
                            traceback.print_exc()
                            ctrl_t[0] = max(0.0, time.perf_counter() - t_loop0)
                            ctrl_t[1] = 0.0
                            ctrl_t[2] = 0.0
                            ctrl_t[3] = 1.0
                    if use_ddp:
                        dist.broadcast(ctrl_t, src=0)
                    new_s = float(ctrl_t[0].item())
                    if step > last_sync_step:
                        avg_dt = max(1e-4, (new_s - last_sync_s) / float(step - last_sync_step))
                    last_sync_s = new_s
                    last_sync_step = step
                    elapsed_loop = new_s
                    stop_now = float(ctrl_t[3].item()) > 0.5
                    t_frac_sync = (
                        step_clock_frac(step / float(max(1, max_steps)))
                        if fixed_step_mode
                        else (elapsed_loop / max(1.0, trunk_budget_s))
                    )
                    if float(ctrl_t[1].item()) > 0.5:
                        _apply_meta_hotswap(wait_s=0.05, restart_loader=True)
                    if float(ctrl_t[2].item()) > 0.5:
                        _apply_extra_hotswap(t_frac_sync=t_frac_sync)
                    if extra_active and (not extra_mix_on) and (not stop_now) and (t_frac_sync < float(args.extra_end_frac) - 0.03):
                        prim_ep_target = max(1.0, float(sel_stats.get("exp_kept_toks", len(toks_base))))
                        if bool(args.extra_smoke_test) or (prim_tokens_seen / prim_ep_target) >= float(args.extra_min_primary_epochs):
                            _enable_extra_mix()
                    if extra_mix_on and (not stop_now) and t_frac_sync >= float(args.extra_end_frac):
                        _switch_to_primary_only()
                else:
                    elapsed_loop = last_sync_s + (step - last_sync_step) * avg_dt
                    stop_now = fixed_step_mode and step >= max_steps

                if rank == 0 and (step == 1 or step % args.log_every == 0 or stop_now):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    stg_dt = max(1e-6, elapsed_loop - stage_start_s)
                    stg_step_s = stg_dt / max(1, stage_steps)
                    stg_tok_s = stage_tokens / stg_dt
                    tot_wall_now = wall_so_far + elapsed_loop
                    rec = {
                        "step": step,
                        "tokens": int(total_tokens),
                        "loop_s": round(elapsed_loop, 2),
                        "wall_s": round(tot_wall_now, 2),
                        "step_s": round(stg_step_s, 4),
                        "tok_per_s": int(round(stg_tok_s)),
                        "loss": round(float(loss.item()), 5),
                        "args_nll": round(args_nll, 5),
                        "lr": round(lr_cur, 6),
                        "r_scale": round(r_scale_cur, 4),
                        "swa_n": int(opt.swa_n),
                        "pema_n": int(opt.pema_n),
                        "extra_mix": bool(extra_mix_on),
                    }
                    if curve_fp is not None:
                        curve_fp.write(json.dumps(rec) + "\n")
                        curve_fp.flush()
                    b_eff_str = f"{cur_B}x{cur_accum}" if cur_accum > 1 else f"{cur_B}"
                    print(
                        f"[{arch_tag}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}Kx{b_eff_str}) "
                        f"wall={tot_wall_now:6.1f}s step_s={stg_step_s:.4f}s tok/s={stg_tok_s/1e6:.2f}M "
                        f"toks={total_tokens/1e6:6.1f}M loss={rec['loss']:.4f} args_nll={args_nll:.4f} "
                        f"lr={lr_cur:.5f} swa={opt.swa_n} pema={opt.pema_n} ext={int(extra_mix_on)} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                if (
                    args.eval_every_steps > 0
                    and (not smoke_mode or int(args.eval_every_steps) < max(1, max_steps))
                    and step % int(args.eval_every_steps) == 0
                    and not stop_now
                    and elapsed_loop < trunk_budget_s - 25.0
                ):
                    eval_wins_ms = val_sel_wins_my if len(val_sel_docs) > 0 else aux_cal_wins_my
                    wh_ms = opt.head_act[:ctok.vocab_size].float()
                    val_bpb_ms = eval_windows_tool_args_bpb(
                        model, wh_ms, ctok, toks_base, cats_base, eval_wins_ms, device, use_ddp, deadline_t=None
                    )
                    seen_bpb_ms = eval_windows_tool_args_bpb(
                        model, wh_ms, ctok, toks_base, cats_base, seen_wins_my, device, use_ddp, deadline_t=None
                    )
                    ms_rec = {
                        "step": step,
                        "tokens": int(total_tokens),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "val_unseen_tool_args_bpb": round(val_bpb_ms, 6),
                        "train_seen_tool_args_bpb": round(seen_bpb_ms, 6),
                    }
                    milestone_evals.append(ms_rec)
                    if rank == 0:
                        print(f"[{arch_tag} milestone] {ms_rec}", flush=True)

                if stop_now:
                    stg_dt = max(1e-6, elapsed_loop - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1,
                        "T": cur_T,
                        "B": cur_B,
                        "accum": cur_accum,
                        "B_eff": cur_B * cur_accum,
                        "steps": stage_steps,
                        "tokens": int(stage_tokens),
                        "end_loop_s": round(elapsed_loop, 2),
                        "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round(stage_tokens / stg_dt)),
                    })
                    break

                wall_frac_next = elapsed_loop / max(1.0, trunk_budget_s)
                t_frac_next = (
                    step_clock_frac(step / float(max(1, max_steps)))
                    if fixed_step_mode
                    else wall_frac_next
                )
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if (not fixed_step_mode) and not near_boundary:
                        if rank == 0:
                            try:
                                ctrl_t[0] = max(0.0, time.perf_counter() - t_loop0)
                            except Exception:
                                pass
                            ctrl_t[1] = 0.0
                            ctrl_t[2] = 0.0
                            ctrl_t[3] = 0.0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_loop = float(ctrl_t[0].item())
                        last_sync_s = elapsed_loop
                        last_sync_step = step
                        t_frac_next = elapsed_loop / max(1.0, trunk_budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state(loader_steps)
                        stg_dt = max(1e-6, elapsed_loop - stage_start_s)
                        stage_log.append({
                            "stage": cur_stage_idx + 1,
                            "T": cur_T,
                            "B": cur_B,
                            "accum": cur_accum,
                            "B_eff": cur_B * cur_accum,
                            "steps": stage_steps,
                            "tokens": int(stage_tokens),
                            "end_loop_s": round(elapsed_loop, 2),
                            "step_s": round(stg_dt / max(1, stage_steps), 5),
                            "tokens_per_s": int(round(stage_tokens / stg_dt)),
                            "handoff": (int(ep_next), round(float(frac_next), 4)),
                        })
                        next_T, next_B, next_accum, next_end_frac = stages[cur_stage_idx + 1]
                        same_loader_shape = (next_T == cur_T) and (next_B == cur_B)
                        if not same_loader_shape:
                            loader.stop()
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_accum, cur_end_frac = next_T, next_B, next_accum, next_end_frac
                        cur_batch_mult = float(cur_T * cur_B * cur_accum) / base_bt
                        stage_steps = 0
                        stage_tokens = 0
                        stage_start_s = elapsed_loop
                        if not same_loader_shape:
                            loader_steps = 0
                            loader = DP.StageLoader(
                                toks, cats_mmap, cur_T, cur_B, rank, world, args.seed + 1000,
                                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                                start_ep=ep_next, start_frac=frac_next,
                            )
                        if rank == 0:
                            print(
                                f"[{arch_tag} stage->{cur_stage_idx+1}] loop_s={elapsed_loop:.1f}s "
                                f"T={cur_T} B={cur_B} accum={cur_accum} B_eff={cur_B * cur_accum}",
                                flush=True,
                            )
        finally:
            if curve_fp is not None:
                curve_fp.close()
            if loader is not None:
                loader.stop()
                loader = None

        if meta_pending:
            _apply_meta_hotswap(wait_s=(0.05 if smoke_mode else 1.5), restart_loader=False)
        if meta_scanner is not None:
            meta_scanner.close()

        # Refuse to silently score 0-step random weights (`nanotb/409` guard) unless `--allow_zero_steps 1`
        if step <= 0 and not bool(args.allow_zero_steps):
            raise RuntimeError(
                f"Training loop exited at step={step} without --allow_zero_steps 1; refusing to save untrained weights."
            )

        if device.type == "cuda":
            torch.cuda.synchronize()

        del ce_ws
        if mtp_ws is not None:
            del mtp_ws
        if mtp_mod is not None:
            del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views, mtp_params
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # 8. Post-Loop FP32 Sync + Focused 5-Arm SWA/PEMA Tournament + Surface Fold + Unbiased Repo-Disjoint `ResBias` + 3-Level EB `id_inv_tau`
        model.eval()
        model.drop_p = 0.0
        if float(args.pema_gamma) > 0.0 and opt.pema_n > 0:
            opt.update_pema(
                gamma=float(args.pema_gamma),
                t_cur=float(total_tokens) / 1e9,
                reorigin=True,
            )
        if bool(args.use_swa) and opt.swa_n > 0:
            opt.update_swa(update_late=True)
        opt.sync_fp32_to_model()

        post_deadline = t_wall0 + hard_stop_wall - 5.0 if not smoke_mode else None
        eval_wins_sel = val_sel_wins_my if len(val_sel_docs) > 0 else aux_cal_wins_my
        bpb_final = eval_windows_tool_args_bpb(
            model, model.lm_head.weight.float(), ctok, toks_base, cats_base, eval_wins_sel, device, use_ddp, deadline_t=None
        )
        prim_ep_done = prim_tokens_seen / max(1.0, float(sel_stats.get("exp_kept_toks", len(toks_base))))
        swa_req_gain = 0.0 if smoke_mode else 0.00015
        swa_info = {
            "enabled": bool(args.use_swa),
            "swa_n": int(opt.swa_n),
            "swa_late_n": int(opt.swa_late_n),
            "pema_n": int(opt.pema_n),
            "prim_epochs_done": round(prim_ep_done, 4),
            "swa_req_gain": round(swa_req_gain, 6),
            "chosen": "final",
            "bpb_final": round(bpb_final, 6) if math.isfinite(bpb_final) else None,
            "rollbacks_done": int(rollbacks_done),
        }
        have_candidates = (bool(args.use_swa) and opt.swa_n >= 2) or (opt.pema_n >= 2)
        if have_candidates and len(cal_docs) > 0 and math.isfinite(bpb_final):
            cand_arms = []
            if opt.pema_n >= 2:
                cand_arms.extend([
                    ("pema_all", "pema", 1.0, 1.0),
                    ("pema_70", "pema", 0.70, 0.70),
                ])
            if bool(args.use_swa) and opt.swa_n >= 2:
                cand_arms.append(("half_late", "blend", (0.5, 0.0, 0.5, 0.0), (0.5, 0.0, 0.5, 0.0)))
                if opt.swa_late_n >= 2:
                    cand_arms.append(("swa_late", "blend", (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 1.0, 0.0)))
                cand_arms.append(("swa_broad", "blend", (0.0, 1.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0)))
            arm_scores = {"final": round(bpb_final, 6)}
            best_name, best_bpb, best_spec = "final", bpb_final, None
            arm_go = torch.ones(1, dtype=torch.int64, device=device)
            for aname, akind, a1, a2 in cand_arms:
                if rank == 0:
                    arm_go[0] = 0 if (post_deadline is not None and time.perf_counter() >= post_deadline - 14.0) else 1
                if use_ddp:
                    dist.broadcast(arm_go, src=0)
                if int(arm_go.item()) == 0:
                    break
                if akind == "pema":
                    opt.sync_pema_to_model(alpha_trunk=a1, alpha_head=a2)
                else:
                    opt.sync_blend_to_model(trunk_w=a1, head_w=a2)
                bpb_a = eval_windows_tool_args_bpb(
                    model, model.lm_head.weight.float(), ctok, toks_base, cats_base, eval_wins_sel, device, use_ddp, deadline_t=None
                )
                if math.isfinite(bpb_a):
                    arm_scores[aname] = round(bpb_a, 6)
                    if (bpb_a < bpb_final - swa_req_gain) and (bpb_a < best_bpb):
                        best_name, best_bpb, best_spec = aname, bpb_a, (akind, a1, a2)
            if best_spec is None:
                opt.restore_final_to_model()
            elif best_spec[0] == "pema":
                opt.sync_pema_to_model(alpha_trunk=best_spec[1], alpha_head=best_spec[2])
            else:
                opt.sync_blend_to_model(trunk_w=best_spec[1], head_w=best_spec[2])
            swa_info.update({
                "chosen": best_name,
                "bpb_best": round(best_bpb, 6),
                "gain_bpb": round(bpb_final - best_bpb, 6),
                "arms": arm_scores,
            })

        opt.clear_swa()
        del opt
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Fold `DualSurface` (`InSurface` + `SurfHead`) directly into `embed.weight` & `lm_head.weight` -> 0 inference FLOPs!
        surf_folded = model.fold_surface_rows()

        # Repo-disjoint unbiased `ResBias` + 3-Level Empirical-Bayes Newton `id_inv_tau` on `aux_cal` -> OOS-gated selection on `val_sel`
        idtau_info = {
            "enabled": bool(args.cal_head_temp or args.use_id_inv_tau or args.use_res_bias),
            "res_bias_chosen": "none",
            "chosen": "tau_1.00",
        }
        if (bool(args.cal_head_temp) or bool(args.use_id_inv_tau) or bool(args.use_res_bias)) and len(cal_docs) > 0:
            tau_go = torch.ones(1, dtype=torch.int64, device=device)
            if rank == 0:
                tau_go[0] = 0 if (post_deadline is not None and time.perf_counter() >= post_deadline - 5.0) else 1
            if use_ddp:
                dist.broadcast(tau_go, src=0)
            if int(tau_go.item()) == 1:
                idtau_info = fit_and_select_post_calibration(
                    model=model,
                    ctok=ctok,
                    canon_lut=tagger.canon_lut,
                    surface_rows_saved=surface_rows_saved,
                    toks=toks_base,
                    cats_mmap=cats_base,
                    aux_wins_my=aux_cal_wins_my,
                    val_wins_my=eval_wins_sel,
                    aux_slot_of_doc=aux_slot_of_doc,
                    val_slot_of_doc=(val_slot_of_doc if len(val_sel_docs) > 0 else aux_slot_of_doc),
                    n_aux_repos=max(1, int(n_aux_repos)),
                    device=device,
                    use_ddp=use_ddp,
                    smoke_mode=smoke_mode,
                    use_res_bias=bool(args.use_res_bias),
                    use_id_inv_tau=bool(args.use_id_inv_tau),
                )
                if idtau_info.get("best_bpb") is not None and math.isfinite(float(idtau_info["best_bpb"])):
                    swa_info["bpb_best"] = float(idtau_info["best_bpb"])
                    if math.isfinite(bpb_final):
                        swa_info["gain_bpb"] = round(bpb_final - float(idtau_info["best_bpb"]), 6)
                swa_info["idtau_info"] = idtau_info

        seen_go = torch.ones(1, dtype=torch.int64, device=device)
        if rank == 0:
            seen_go[0] = 0 if (post_deadline is not None and time.perf_counter() >= post_deadline - 1.5) else 1
        if use_ddp:
            dist.broadcast(seen_go, src=0)
        seen_bpb_final = (
            eval_windows_tool_args_bpb(
                model, model.lm_head.weight.float(), ctok, toks_base, cats_base, seen_wins_my, device, use_ddp, deadline_t=None
            )
            if int(seen_go.item()) == 1
            else float("nan")
        )

        save_err = [None]
        if rank == 0:
            try:
                assert step > 0 or bool(args.allow_zero_steps), "Refusing to save 0-step checkpoint without --allow_zero_steps 1"
                runner_chk = M._M(model, ctok, device, context=T_final)
                causal_diff = verify_runner_causality(runner_chk, ctok, T_final)
                assert causal_diff < 1e-3, f"In-run causality/statelessness check failed: max_diff={causal_diff}"

                total_wall_s = time.perf_counter() - t_wall0
                summary = {
                    "arch": arch_tag,
                    "layers": int(mcfg["layers"]),
                    "hidden": int(mcfg["hidden"]),
                    "inter": int(mcfg["inter"]),
                    "heads": int(mcfg["heads"]),
                    "swa_period": int(mcfg["swa_period"]),
                    "full_attn_offset": int(mcfg["full_attn_offset"]),
                    "n_layers_per_attn_res_block": int(mcfg["n_layers_per_attn_res_block"]),
                    "ar_reset_boundary": bool(mcfg["ar_reset_boundary"]),
                    "loop_num_passes": int(mcfg["loop_num_passes"]),
                    "emb_sqrtD": bool(mcfg["emb_sqrtD"]),
                    "use_holo": bool(mcfg["use_holo"]),
                    "use_x0_mlp": bool(mcfg["use_x0_mlp"]),
                    "use_hydra_out": bool(mcfg["use_hydra_out"]),
                    "hydra_out_heads": int(mcfg["hydra_out_heads"]),
                    "hydra_out_dim": int(mcfg["hydra_out_dim"]),
                    "use_fourier_attn": bool(mcfg["use_fourier_attn"]),
                    "fourier_near": int(mcfg["fourier_near"]),
                    "fourier_nfreq": int(mcfg["fourier_nfreq"]),
                    "use_hydra_mem": bool(mcfg["use_hydra_mem"]),
                    "use_canon_ac": bool(mcfg["use_canon_ac"]),
                    "use_canon_d": bool(mcfg["use_canon_d"]),
                    "canon_swiglu_fused": bool(canon_swiglu_ok),
                    "use_subscale": bool(mcfg["use_subscale"]),
                    "logit_softcap_mode": str(mcfg["logit_softcap_mode"]),
                    "softcap": float(mcfg["softcap"]),
                    "use_smear": bool(mcfg["use_smear"]),
                    "indep_head": bool(mcfg["indep_head"]),
                    "dual_surface": bool(args.use_dual_head_surface),
                    "head_marginal_mode": str(args.head_marginal_mode),
                    "head_marginal": bool(has_head_bias),
                    "args_win_pow": float(args.args_win_pow),
                    "res_bias_chosen": idtau_info.get("res_bias_chosen"),
                    "idtau_chosen": idtau_info.get("chosen"),
                    "n_aux_cal_docs": int(len(aux_cal_docs)),
                    "n_val_sel_docs": int(len(val_sel_docs)),
                    "n_train_excl_docs": int(len(holdout_set)),
                    "extra_active": bool(extra_active),
                    "extra_stats": extra_stats_cur,
                    "param_counts": pcounts,
                    "steps": step,
                    "total_tokens": int(total_tokens),
                    "setup_wall_s": round(wall_so_far, 2),
                    "loop_wall_s": round(elapsed_loop, 2),
                    "total_train_wall_s": round(total_wall_s, 2),
                    "tokens_per_s_loop": int(round(total_tokens / max(1e-6, elapsed_loop))),
                    "stages": stage_log,
                    "selection": sel_stats,
                    "swa_info": swa_info,
                    "val_unseen_tool_args_bpb": swa_info.get("bpb_best", swa_info.get("bpb_final")),
                    "train_seen_tool_args_bpb": round(seen_bpb_final, 6) if math.isfinite(seen_bpb_final) else None,
                    "milestone_evals": milestone_evals,
                    "surface_folded": bool(surf_folded),
                    "pmi_init_width": int(pmi_width),
                    "checkpoint_loop": bool(mcfg["checkpoint_loop"]),
                    "causal_max_diff": float(causal_diff),
                }
                os.makedirs(args.out, exist_ok=True)
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(mcfg, f, indent=2)
                with open(os.path.join(args.out, "train_summary.json"), "w", encoding="utf-8") as f:
                    json.dump(summary, f, indent=2)
                torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
                print(f"[{arch_tag} done] {json.dumps(summary)}", flush=True)
            except Exception as exc:
                traceback.print_exc()
                save_err = [repr(exc)]

        if use_ddp:
            dist.broadcast_object_list(save_err, src=0)
        if save_err[0] is not None:
            raise RuntimeError(f"Rank-0 final check/save failed: {save_err[0]}")
    finally:
        if loader is not None:
            loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        if device.type == "cuda":
            torch.cuda.synchronize()
        del toks, cats_mmap, toks_base, cats_base, extra_toks_mmap, extra_cats_mmap
        gc.collect()
        if extra_builder is not None:
            extra_builder.close(rank=rank)
        _cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    _run_main()
