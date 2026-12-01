"""Zero-Pad D=1024 Multi-Member Hybrid Copy-GAU + SwiGLU + Dual-Site Canonical LazyEngram
+ SurfaceEmbed + 2x2 Uniform SWA + Analytical SwiGLU/Engram/3TS TTT + Wolpert SessionPointer + RenderCopyV2 (`sr-23/exp03`).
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

import data_setup as DS
import model as M

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)
    ap.add_argument("--num_members", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--short_window", type=int, default=2048)
    ap.add_argument("--window_pattern", type=str, default="SSSL")
    ap.add_argument("--window_schedule", type=str, default="1024,2048,4096,-1")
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
    ap.add_argument("--use_ctw_isocopy", type=int, default=1)
    ap.add_argument("--use_holo", type=int, default=1)
    ap.add_argument("--use_lexmix_v", type=int, default=1)
    ap.add_argument("--use_ssmax", type=int, default=1)
    ap.add_argument("--use_ptr_sink", type=int, default=1)
    ap.add_argument("--use_recency", type=int, default=1)
    ap.add_argument("--use_lexsym_init", type=int, default=1)
    ap.add_argument("--s_iso_init", type=float, default=0.25)
    ap.add_argument("--ctw0_diag_init", type=float, default=0.5)
    ap.add_argument("--ctw0_bias_init", type=float, default=-2.0)
    ap.add_argument("--holo_gammas", type=str, default="0.35,0.65,0.82")
    ap.add_argument("--atom_init", type=float, default=0.25)
    # SurfaceEmbed + Annealed Dropout + Progressive 3-Stage + WSD + Uniform SWA
    ap.add_argument("--use_surface_embed", type=int, default=1)
    ap.add_argument("--drop_p_init", type=float, default=0.04)
    ap.add_argument("--drop_anneal_end", type=float, default=0.85)
    ap.add_argument("--prog_3stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.16)
    ap.add_argument("--stage2_end", type=float, default=0.68)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.78)
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--mom_cooldown", type=int, default=1)
    ap.add_argument("--crit_batch_exp", type=float, default=0.35)
    ap.add_argument("--sde_ramp_steps", type=int, default=32)
    ap.add_argument("--horizon_b2", type=int, default=1)
    # Data Packing + ctx_warmup=128 + Orphan-Copy Damping + Forked Pre-CUDA Setup
    ap.add_argument("--stratify_shards", type=int, default=16)
    ap.add_argument("--one_win_per_sess", type=int, default=1)
    ap.add_argument("--ctx_warmup", type=int, default=128)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--tier_a_frac", type=float, default=0.78)
    ap.add_argument("--repo_alpha", type=float, default=0.50)
    ap.add_argument("--res0_rel", type=float, default=0.16)
    ap.add_argument("--dup_rel", type=float, default=0.22)
    ap.add_argument("--meta_timeout_s", type=float, default=90.0)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=75.0)
    ap.add_argument("--setup_workers", type=int, default=64)
    # 10-Category Loss Weights + Coalesced 4-View EM Suffix Prior + HomoConj-CE + TF-MTP-{2,3}
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_orphan_copy_rel", type=float, default=0.42)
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
    ap.add_argument("--mtp2_weight", type=float, default=0.12)
    ap.add_argument("--mtp3_weight", type=float, default=0.06)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--use_suffix_prior", type=int, default=1)
    ap.add_argument("--use_coalesced_prior", type=int, default=1)
    # Post-Training Stack: SWA + TTT + Multi-Trunk Wolpert Pointer + RenderCopyV2
    ap.add_argument("--smem_ce", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--use_pointer", type=int, default=1)
    ap.add_argument("--ptr_dual_depth", type=int, default=1)
    ap.add_argument("--ptr_fit_docs", type=int, default=96)
    ap.add_argument("--ptr_iters", type=int, default=240)
    ap.add_argument("--ptr_wolpert_epochs", type=int, default=2)
    ap.add_argument("--dyn_eval", type=int, default=1)
    ap.add_argument("--dyn_holdout_docs", type=int, default=24)
    ap.add_argument("--swa_holdout_docs", type=int, default=12)
    ap.add_argument("--use_rendercopy", type=int, default=1)
    ap.add_argument("--rc_steps", type=int, default=160)
    ap.add_argument("--fisher_prior_alpha", type=float, default=4.0)
    # Dual-Site Canonical LazyEngram + Uniform SWA + Budget Controller
    ap.add_argument("--use_engram", type=int, default=1)
    ap.add_argument("--engram_buckets", type=int, default=524288)
    ap.add_argument("--engram_heads", type=int, default=4)
    ap.add_argument("--engram_dim", type=int, default=256)
    ap.add_argument("--engram_gate_groups", type=int, default=16)
    ap.add_argument("--engram_lr", type=float, default=0.025)
    ap.add_argument("--engram_wd", type=float, default=0.015)
    ap.add_argument("--use_bos_align", type=int, default=1)
    ap.add_argument("--use_tail_ema", type=int, default=1)
    ap.add_argument("--tail_ema_start", type=float, default=0.88)
    ap.add_argument("--tail_ema_decay", type=float, default=-1.0)
    ap.add_argument("--train_wall_s", type=float, default=-1.0)
    ap.add_argument("--target_train_wall", type=float, default=-1.0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--log_every", type=int, default=50)
    args = ap.parse_args()
    if args.target_train_wall > 0.0:
        args.train_wall_s = float(args.target_train_wall)
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d, self.n_ctx, self.eps = int(d), int(n_ctx_toks), float(eps)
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
        dt, D = h_sel.dtype, self.d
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
        wsd_f, cd_prog = 1.0, 0.0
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
    return lr, af, (cd_prog if mom_cooldown else 0.0)


@torch.no_grad()
def build_head_fisher_precond(row_nu: torch.Tensor, cum_b2_head: float, prior_alpha: float = 4.0) -> torch.Tensor:
    bc2 = max(1e-6, 1.0 - float(cum_b2_head))
    row_v = row_nu.detach().float() / bc2
    pos = row_v[row_v > 0]
    if pos.numel() >= 16 and prior_alpha > 0.0:
        med_v = max(float(pos.median().item()), 1e-30)
        rel = (row_v / med_v).clamp(min=0.0, max=256.0)
        return torch.rsqrt(1.0 + float(prior_alpha) * rel).contiguous()
    return torch.ones_like(row_v).contiguous()


def resolve_budget_and_members(args):
    is_speedrun = os.environ.get("NANOTB_MODE", "") == "speedrun"
    raw_env_b = float(os.environ.get("NANOTB_BUDGET_SECONDS", "21600.0"))
    if args.num_members > 0:
        K = int(args.num_members)
    elif is_speedrun:
        K = 2 if raw_env_b >= 7200.0 else 1
    else:
        K = 1

    if K == 1:
        score_reserve_s = 120.0 if raw_env_b <= 1050.0 else (180.0 if raw_env_b <= 4000.0 else 220.0)
    else:
        score_reserve_s = float(175 * K + 90) if raw_env_b >= 14400.0 else float(145 * K + 65)

    post_cal_reserve_s = (
        18.0
        + 18.0 * K
        + ((16.0 + 6.0 * K) if args.use_pointer else 0.0)
        + (12.0 if args.use_rendercopy else 0.0)
    )
    if raw_env_b <= 1050.0:
        post_cal_reserve_s = min(post_cal_reserve_s, 36.0)

    return is_speedrun, raw_env_b, K, score_reserve_s, post_cal_reserve_s


def get_member_specs(args, K: int):
    parse_ws = lambda s: [int(x.strip()) for x in s.split(",") if x.strip()] if s else None
    base_ws = parse_ws(args.window_schedule)
    if K <= 1:
        return [{
            "name": "member_0_wide16L",
            "layers": int(args.layers),
            "hidden": int(args.hidden),
            "mlp_dim": int(args.mlp_dim),
            "window_schedule": base_ws,
            "rope_theta": float(args.rope_theta),
            "engram_hash_seed": 0,
            "epoch_offset": 0,
            "budget_weight": 1.0,
        }]
    # Respect miniature dimensions when running fast smoke tests
    is_mini = (0 < args.max_steps <= 16) and (args.layers < 16 or args.hidden < 1024)
    if is_mini:
        l0, l1, l2 = int(args.layers), max(2, int(args.layers) + 2), max(2, int(args.layers) - 2)
        d_m = int(args.hidden)
        m0, m1, m2 = int(args.mlp_dim), int(args.mlp_dim), int(args.mlp_dim)
    else:
        # Both 16L and 24L divide evenly by 8 GPUs (0.0% Muon PolarExpress shard padding!)
        l0, l1, l2 = 16, 24, 16
        d_m = int(args.hidden)
        m0, m1, m2 = 3072, 3072, 3584

    specs = [
        {
            "name": "member_0_wide16L_engram",
            "layers": l0,
            "hidden": d_m,
            "mlp_dim": m0,
            "window_schedule": [1024, 2048, 4096, -1],
            "rope_theta": 1000000.0,
            "use_engram": bool(args.use_engram),
            "engram_hash_seed": 0,
            "epoch_offset": 0,
            "budget_weight": 0.50,
        },
        {
            "name": "member_1_deep24L_dense",
            "layers": l1,
            "hidden": d_m,
            "mlp_dim": m1,
            "window_schedule": [1024, 2048, 4096, -1],
            "rope_theta": 500000.0,
            "use_engram": False,
            "engram_hash_seed": 1,
            "epoch_offset": 3,
            "budget_weight": 0.50,
        },
        {
            "name": "member_2_wide16L_b",
            "layers": l2,
            "hidden": d_m,
            "mlp_dim": m2,
            "window_schedule": [2048, 4096, 8192, -1],
            "rope_theta": 2000000.0,
            "use_engram": False,
            "engram_hash_seed": 2,
            "epoch_offset": 7,
            "budget_weight": 0.36,
        },
    ][:K]
    sw = sum(s["budget_weight"] for s in specs)
    for s in specs:
        s["budget_weight"] = s["budget_weight"] / sw
    return specs


@torch.no_grad()
def evaluate_swa_2x2(
    model,
    opt,
    engram_opt,
    ctok,
    toks,
    cats_mmap,
    offs,
    swa_docs,
    device: torch.device,
    rank: int,
    world: int,
    max_len: int,
    shard_docs_lpt_fn,
):
    """Evaluates all 4 `(trunk_swa x vocab_swa)` variants in-place on `swa_docs` (`tool_args` BPB)."""
    t0 = time.perf_counter()
    if not opt.has_tail_ema():
        row_nu = opt.sync_fp32_to_model()
        if engram_opt is not None:
            engram_opt.sync_to_model(use_ema=False)
        return row_nu, {"winner": "live_no_ema", "cal_s": 0.0}

    if len(swa_docs) == 0:
        row_nu = opt.sync_variant_to_model(True, True)
        if engram_opt is not None:
            engram_opt.sync_to_model(use_ema=True)
        return row_nu, {"winner": "trunk1_vocab1_default", "cal_s": 0.0}

    my_docs = shard_docs_lpt_fn(swa_docs, offs, rank, world, max_len=max_len)
    r_dim = int(model.c.get("rope_dim", model.c["head_dim"] // 2))
    rope_cos, rope_sin = M.rope_tables(max_len, r_dim, model.c["rope_theta"], device)
    eos_id = int(model.c["eos_id"])
    eot_id = int(model.c.get("eot_id", -1))

    win_list = []
    local_bytes = 0.0
    for doc in my_docs:
        lo, hi = int(offs[doc, 0]), int(offs[doc, 1])
        if hi - lo > max_len:
            lo = hi - max_len
        if hi - lo < 32:
            continue
        ids_np = np.array(toks[lo:hi], dtype=np.int64)
        tags_np = np.array(cats_mmap[lo + 1 : hi], dtype=np.uint8)
        arg_idx = np.flatnonzero((tags_np == 6) | (tags_np == 7))
        if len(arg_idx) == 0:
            continue
        local_bytes += float(ctok.pb_lens[ids_np[arg_idx + 1]].sum())
        ids_1d = torch.from_numpy(ids_np).to(device)
        arg_t = torch.from_numpy(arg_idx).to(device=device, dtype=torch.long)
        cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_1d[None], eos_id=eos_id)
        cos_r = rope_cos.index_select(0, pos_r)
        sin_r = rope_sin.index_select(0, pos_r)
        lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
        sl_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
        win_list.append((ids_1d, arg_t, cu_r, cos_r, sin_r, dk_r, lp_r, sl_r))

    combos = [(False, False), (True, False), (False, True), (True, True)]
    scores = {}
    best_pair = (True, True)
    best_bpb = float("inf")
    for t_swa, v_swa in combos:
        opt.sync_variant_to_model(t_swa, v_swa)
        if engram_opt is not None:
            engram_opt.sync_to_model(use_ema=t_swa)
        model.eval()
        nll_s = 0.0
        W = model.lm_head.weight
        for ids_1d, arg_t, cu_r, cos_r, sin_r, dk_r, lp_r, sl_r in win_list:
            h = model.hidden(ids_1d, cos_r, sin_r, dk_r, cu_r, max(1, len(ids_1d)), log_pos=lp_r, sink_local=sl_r)
            h_a = h.index_select(0, arg_t)
            lg_a = (h_a @ W.to(h_a.dtype).t()).float()
            nll_s += float(F.cross_entropy(lg_a, ids_1d.index_select(0, arg_t + 1), reduction="sum").item())
        st = torch.tensor([nll_s, local_bytes], dtype=torch.float64, device=device)
        if world > 1 and dist.is_initialized():
            dist.all_reduce(st)
        tot_nll, tot_b = float(st[0].item()), float(st[1].item())
        bpb = (tot_nll / math.log(2.0)) / max(1.0, tot_b) if tot_b > 0 else 0.0
        key_s = f"t{int(t_swa)}_v{int(v_swa)}"
        scores[key_s] = round(bpb, 6)
        if tot_b > 0 and bpb < best_bpb:
            best_bpb = bpb
            best_pair = (t_swa, v_swa)

    if world > 1 and dist.is_initialized():
        idx_t = torch.tensor([combos.index(best_pair)], dtype=torch.int32, device=device)
        dist.broadcast(idx_t, src=0)
        best_pair = combos[int(idx_t.item())]

    win_row_nu = opt.sync_variant_to_model(best_pair[0], best_pair[1])
    if engram_opt is not None:
        engram_opt.sync_to_model(use_ema=best_pair[0])
    cal_s = round(time.perf_counter() - t0, 2)
    win_name = f"t{int(best_pair[0])}_v{int(best_pair[1])}"
    if rank == 0:
        print(f"[swa 2x2] t={cal_s:.2f}s winner={win_name} scores={scores}", flush=True)
    return win_row_nu, {"winner": win_name, "scores": scores, "cal_s": cal_s}


def verify_full_stack_causality(
    members, ctok, device, seq_len: int, dyn_cfgs, head_fishers, ens_weights, ens_temps, ptr_head, rc_head
) -> float:
    chunks = [int(c.get("chunk", 256)) for c in dyn_cfgs if c] or [256]
    c_sz = max(64, max(chunks))
    T_chk = min(int(seq_len), max(c_sz * 2 + 73, 580))
    if T_chk < 16:
        return 0.0
    w_wrap = M._M(
        members, ctok, device, seq_len,
        dyn_cfgs=dyn_cfgs, head_fishers=head_fishers,
        ens_weights=ens_weights, ens_temps=ens_temps,
        pointer=ptr_head, rendercopy=rc_head,
    )
    g = torch.Generator().manual_seed(4242)
    V = int(members[0].c["vocab"])
    x = torch.randint(0, max(2, V - 16), (1, T_chk), generator=g, dtype=torch.long)
    if T_chk > 128:
        tr_en, tr_ex = w_wrap.sids.get("resp_en", -1), w_wrap.sids.get("resp_ex", -1)
        if tr_en >= 0 and tr_ex >= 0:
            x[0, 12] = int(tr_en)
            x[0, 44] = int(tr_ex)
        x[0, T_chk // 3] = int(members[0].c["eos_id"])
    cut = T_chk // 2 + 17
    if w_wrap.tc_enter_id >= 0 and T_chk > 96:
        x[0, max(4, T_chk // 5)] = int(w_wrap.tc_enter_id)
        x[0, max(8, cut - 14)] = int(w_wrap.tc_enter_id)
        if cut + 20 < T_chk and w_wrap.sids.get("resp_en", -1) >= 0 and w_wrap.sids.get("resp_ex", -1) >= 0:
            x[0, cut + 4] = int(w_wrap.sids["resp_en"])
            x[0, cut + 18] = int(w_wrap.sids["resp_ex"])
    y = x.clone()
    y[:, cut:] = torch.randint(0, max(2, V - 16), (1, T_chk - cut), generator=g, dtype=torch.long)
    lx = w_wrap.logits(x)[:, :cut]
    ly = w_wrap.logits(y)[:, :cut]
    return float((lx - ly).abs().max().item())


def _run_main():
    t_wall0 = time.perf_counter()
    args = parse()
    use_ddp = "RANK" in os.environ
    local_rank_env = int(os.environ.get("LOCAL_RANK", "0"))
    global_rank_env = int(os.environ.get("RANK", "0"))

    # 1. Pre-CUDA Fused Forked Setup on rank 0 (ZERO CUDA calls before fork!)
    retok_tmp_dir = None
    loader = None
    _run_ok = False
    try:
        ctok, tagger, toks, cats_mmap, retok_tmp_dir, plan_obj = DS.run_pre_cuda_corpus_setup(
            args, local_rank_env, global_rank_env
        )

        # 2. Initialize CUDA + NCCL Process Group AFTER forked CPU workers have exited cleanly
        if use_ddp:
            if torch.cuda.is_available():
                torch.cuda.set_device(local_rank_env)
                device = torch.device("cuda", local_rank_env)
                dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=1800))
            else:
                dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=1800))
                device = torch.device("cpu")
            rank, world = dist.get_rank(), dist.get_world_size()
            dist.barrier()
        else:
            rank, world = 0, 1
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        DS.cleanup_setup_markers(args.out, retok_tmp_dir, rank)

        from nanotb import clock
        import cuda_kernels as CK
        import fit_pointer as FP
        import optim_zero1 as OZ
        import pointer as P
        import rendercopy as RC
        import suffix_prior as SP
        import swiglu_sph_ttt as TTT

        try:
            torch._dynamo.config.recompile_limit = max(64, int(getattr(torch._dynamo.config, "recompile_limit", 8)))
            torch._dynamo.config.cache_size_limit = max(64, int(getattr(torch._dynamo.config, "cache_size_limit", 8)))
            if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
                torch._dynamo.config.accumulated_recompile_limit = max(
                    256, int(getattr(torch._dynamo.config, "accumulated_recompile_limit", 64))
                )
        except Exception:
            pass
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        offs = plan_obj["offs"]
        sess_hashes = plan_obj["sess_hashes"]
        shard_of = plan_obj["shard_of"]
        eff_shards = plan_obj["eff_shards"]
        wolpert_docs = plan_obj["wolpert_docs"]
        val_docs = plan_obj["val_docs"]
        swa_docs = plan_obj["swa_docs"]
        holdout_docs = plan_obj["holdout_docs"]
        p_inc = plan_obj["p_inc"]
        repo_ids = plan_obj["repo_ids"]
        sel_stats = plan_obj["sel_stats"]
        retok_stats = plan_obj["retok_stats"]
        tok_src_path = plan_obj["tok_src_path"]
        holdout_set = set(holdout_docs)

        probe_counts, w_tc_shell, w_reply, anneal_min = DS.probe_corpus_adaptation(cats_mmap, offs, args)
        resampler = DS.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)

        is_speedrun, raw_env_b, K, score_reserve_s, post_cal_reserve_s = resolve_budget_and_members(args)
        member_specs = get_member_specs(args, K)
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        holo_gammas = tuple(float(x.strip()) for x in args.holo_gammas.split(",") if x.strip())
        eot_id_tok = ctok.token_to_id("<|eot_id|>")
        eot_id = -1 if eot_id_tok is None else int(eot_id_tok)
        special_id_list = list(ctok.special_tokens.values())

        # Shared 10-Category Loss LUTs (`0..8` + `9: orphan_copy`) & Coalesced 4-Emission Suffix Tables
        w_dead_lut = torch.tensor([args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor([0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0], dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, float(args.w_orphan_copy_rel)], dtype=torch.float32, device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0, float(args.w_orphan_copy_rel)], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, True, True, True, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(tagger.phi_arr).to(device=device, dtype=torch.long)
        bij_lut_gpu = torch.from_numpy(tagger.bij_lut).to(device=device, dtype=torch.long) if bool((tagger.bij_lut >= 0).any()) else None
        has_conj_vocab = (int(np.sum(tagger.phi_arr >= 0)) > 0) and (args.beta_conj_max > 0.0)
        anneal_min_dead = 1.0 if anneal_min >= 0.999 else 0.25
        anneal_min_src = 1.0 if anneal_min >= 0.999 else 0.50

        if args.use_suffix_prior:
            sp_can, sp_emit, sp_gut, sp_nl = P.tables(ctok, tagger.canon_lut)
            sp_can_gpu = sp_can.to(device=device, dtype=torch.long)
            sp_emit_gpu = sp_emit.to(device=device, dtype=torch.long)
            sp_gut_gpu = sp_gut.to(device=device, dtype=torch.bool) if args.use_coalesced_prior else None
            sp_nl_gpu = sp_nl.to(device=device, dtype=torch.long) if args.use_coalesced_prior else None
        else:
            sp_can_gpu = sp_emit_gpu = sp_gut_gpu = sp_nl_gpu = None

        if not args.smem_ce and device.type == "cuda":
            CK._CE_KERNEL_CACHE[(torch.cuda.current_device(), ctok.vocab_size)] = None
        smem_ok = CK.verify_dense_bf16_ce(ctok.vocab_size, member_specs[0]["hidden"], device) if args.smem_ce else False
        if args.compile and device.type == "cuda":
            OZ.compile_optim_helpers()

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        setup_wall_s = time.perf_counter() - t_wall0
        if is_speedrun:
            max_safe_train_wall = max(45.0, raw_env_b - score_reserve_s)
            if args.train_wall_s > 0:
                target_wall_s = min(float(args.train_wall_s), max_safe_train_wall)
            else:
                target_wall_s = max_safe_train_wall
            if use_ddp:
                t_sync = torch.tensor([target_wall_s], dtype=torch.float32, device=device)
                dist.broadcast(t_sync, src=0)
                target_wall_s = float(t_sync.item())
        else:
            clock.init(args.out)
            raw_clk_b = float(clock.budget_seconds())
            target_wall_s = min(raw_clk_b, float(args.train_wall_s)) if args.train_wall_s > 0 else raw_clk_b

        if rank == 0:
            print(
                f"[setup] wall={setup_wall_s:.2f}s mode={'speedrun' if is_speedrun else 'clocked'} K={K} "
                f"env_budget={raw_env_b:.0f}s score_rsv={score_reserve_s:.0f}s post_rsv={post_cal_reserve_s:.0f}s "
                f"target_train_wall={target_wall_s:.1f}s tok_fit={plan_obj['t_tok_fit']:.1f}s "
                f"fused_retok_pretag={retok_stats['retok_s']:.1f}s(w={retok_stats['workers']}) "
                f"docs={retok_stats['n_docs']} toks={retok_stats['total_toks']/1e9:.3f}B "
                f"holdouts=(wolpert={len(wolpert_docs)},val={len(val_docs)},swa={len(swa_docs)}) "
                f"V={ctok.vocab_size} smem_ce={smem_ok} sel={sel_stats}",
                flush=True,
            )

        # 3. Train K Heterogeneous Members Sequentially with Dynamic Wall Self-Balancing + CPU Offload
        trained_members = []
        trained_fishers = []
        member_summaries = []
        use_bos_align = bool(args.use_bos_align)
        use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)

        for m_idx, spec in enumerate(member_specs):
            m_seed = int(args.seed) + m_idx * 1009
            m_layers = int(spec["layers"])
            m_hidden = int(spec["hidden"])
            m_mlp = int(spec["mlp_dim"])
            m_win_sched = spec["window_schedule"]
            m_theta = float(spec["rope_theta"])
            ep_off = int(spec["epoch_offset"])

            if args.prog_3stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
                if 2048 <= T_final <= 32768:
                    # Constant 262K tok/step (16Kx16 -> 32Kx8): 84% at native 32K, <34 GiB HBM on 24L,
                    # zero batch-jump LR spike at cooldown, and 2x more orthogonalized Muon steps!
                    stages = [
                        (max(512, T_final // 2), B_final * 2, float(args.stage1_end)),
                        (T_final, B_final, 2.0),
                    ]
                else:
                    stages = [
                        (max(128, T_final // 4), B_final * 2, float(args.stage1_end)),
                        (max(256, T_final // 2), B_final, float(args.stage2_end)),
                        (T_final, B_final, 2.0),
                    ]
            else:
                stages = [(T_final, B_final, 2.0)]

            layer_windows = []
            for l_i in range(m_layers):
                if m_win_sched:
                    w_raw = int(m_win_sched[l_i % len(m_win_sched)])
                    layer_windows.append(-1 if (w_raw < 0 or l_i == m_layers - 1) else w_raw)
                else:
                    pat = args.window_pattern.upper()
                    is_long = (pat[l_i % len(pat)] == "L") or (l_i == m_layers - 1)
                    layer_windows.append(-1 if is_long else int(args.short_window))

            epoch_cache = {}
            def pack_fn(T_stage: int, ep: int, _lw=layer_windows):
                cw = min(int(args.ctx_warmup), T_stage // 4)
                return DS.pack_epoch_sharded_bins(
                    offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    ctx_warmup=cw, epoch=ep, layer_windows=_lw,
                )
            for (T_s, _, _) in stages:
                if (T_s, ep_off) not in epoch_cache:
                    epoch_cache[(T_s, ep_off)] = pack_fn(T_s, ep_off)

            eff_engram_buckets = int(args.engram_buckets)
            if device.type != "cuda" and 0 < args.max_steps <= 16 and eff_engram_buckets > 4096:
                eff_engram_buckets = 4096
            eff_eg_groups = min(int(args.engram_gate_groups), m_hidden)
            while eff_eg_groups > 1 and (m_hidden % eff_eg_groups) != 0:
                eff_eg_groups //= 2

            mcfg = dict(
                M.CONFIG,
                vocab=ctok.vocab_size,
                bos_id=ctok.bos_id,
                eos_id=ctok.eos_id,
                eot_id=eot_id,
                layers=m_layers,
                hidden=m_hidden,
                mlp_dim=m_mlp,
                heads=args.heads,
                kv_heads=args.kv_heads,
                gate_groups=args.gate_groups,
                head_dim=args.head_dim,
                rope_dim=args.rope_dim,
                seq_len=T_final,
                short_window=args.short_window,
                window_pattern=args.window_pattern,
                window_schedule=m_win_sched,
                rope_theta=m_theta,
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
                use_engram=bool(spec.get("use_engram", bool(args.use_engram))),
                engram_buckets=eff_engram_buckets,
                engram_heads=int(args.engram_heads),
                engram_dim=int(args.engram_dim),
                engram_gate_groups=eff_eg_groups,
                engram_hash_seed=int(spec["engram_hash_seed"]),
                use_bos_align=use_bos_align,
                drop_p=0.0,
            )
            model = M.MHGAU(mcfg).to(device)
            model.reset_parameters(m_seed)
            engram_lut_stats = model.init_engram_luts(ctok) if mcfg["use_engram"] else {}
            surf_stats = (
                model.init_surface_embed(ctok, tagger.canon_lut, special_ids=special_id_list)
                if args.use_surface_embed
                else None
            )

            opt = OZ.ShardedSplitMuonH(model, rank=rank, world=world, horizon_b2=bool(args.horizon_b2), mom_warm_steps=200)
            engram_opt = (
                OZ.SparseLazyEngramOptimizer(model, rank=rank, world=world, wd=float(args.engram_wd))
                if mcfg["use_engram"]
                else None
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
            rope_cos, rope_sin = M.rope_tables(T_final, args.rope_dim, m_theta, device)

            max_local_toks = max((B_s // world) * T_s for (T_s, B_s, _) in stages)
            use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
            mtp_cap = min(int(args.mtp_cap), max_local_toks)
            if use_mtp:
                mtp_mod = ToolCallMTPAdapter(m_hidden, eps=mcfg["eps"]).to(device)
                mtp_mod.init_weights(m_seed)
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
                mtp_opt = torch.optim.AdamW(
                    mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
                )
                mtp_ws = CK.DenseBF16CEWorkspace(
                    chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
                )
                mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
            else:
                mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None
                mtp_params = []

            ce_chunk_eff = min(int(args.ce_chunk), max_local_toks)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=world
            )
            args_stats_out = [
                torch.zeros((), dtype=torch.float32, device=device),
                torch.zeros((), dtype=torch.float32, device=device),
            ]
            depth_lr_scale = (16.0 / float(max(16, m_layers))) ** 0.20
            base_scale = (512.0 / m_hidden) ** 0.5 * depth_lr_scale * args.lr_mult
            peak_lr = 0.02 * base_scale
            peak_adam_lr = 0.008 * base_scale
            peak_mtp_lr = 0.003 * base_scale
            peak_engram_lr = float(args.engram_lr) * float(args.lr_mult)
            head_works = []

            def run_step(batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float, t_frac_cur: float = 0.0, batch_mult: float = 1.0):
                ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
                vf = valid.to(torch.float32)
                cat_idx = cat_tgt.long()
                if t_frac_cur <= args.anneal_start:
                    af_dead = af_src = 1.0
                else:
                    a_prog = min(1.0, max(0.0, (t_frac_cur - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start)))
                    af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
                    af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
                p_cal = min(1.0, max(0.0, (t_frac_cur - args.stage2_end) / 0.20))
                w6_cur = (1.0 - p_cal) * args.w_args_synth + p_cal * args.w_args
                w7_cur = (1.0 - p_cal) * args.w_args_copy + p_cal * args.w_args
                if t_frac_cur >= args.stage2_end:
                    stg12_scale = 0.0
                elif t_frac_cur <= args.stage1_end:
                    stg12_scale = 1.0
                else:
                    stg12_scale = 1.0 - (t_frac_cur - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)
                beta_conj_cur = (args.beta_conj_max * stg12_scale) if has_conj_vocab else 0.0
                lam2_cur = (args.mtp2_weight * stg12_scale) if use_mtp else 0.0
                lam3_cur = (args.mtp3_weight * stg12_scale) if use_mtp else 0.0

                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )
                w_tot = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask = ((cat_tgt == 6) | (cat_tgt == 7) | (cat_tgt == 9)).to(torch.float32) * vf
                if sp_can_gpu is not None and t_frac_cur > 0.12:
                    odds = SP.target_odds(
                        ids, tgt, int(ctok.eos_id), sp_can_gpu, sp_emit_gpu,
                        is_gutter=sp_gut_gpu, nl_indent=sp_nl_gpu,
                    )
                    a_mask = a_mask * (1.0 + odds)

                conj_tgt = (
                    torch.where(conj_cat_lut.index_select(0, cat_idx) & valid, phi_lut_gpu.index_select(0, tgt), -1)
                    if beta_conj_cur > 0.0
                    else None
                )

                mtp_active = use_mtp and (lam2_cur > 0.0 or lam3_cur > 0.0)
                idx2 = idx3 = w2_sel = w3_sel = None
                w2_sum = torch.zeros((), dtype=torch.float32, device=device)
                w3_sum = torch.zeros((), dtype=torch.float32, device=device)
                if mtp_active:
                    N_loc = valid.shape[0]
                    if lam2_cur > 0.0 and N_loc >= 2:
                        w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * (valid[:-1] & valid[1:]).to(torch.float32)
                        w2_sel, idx2 = torch.topk(w2_cand, k=min(mtp_cap, N_loc - 1), largest=True, sorted=False)
                        w2_sum = w2_sel.sum()
                    if lam3_cur > 0.0 and N_loc >= 3:
                        w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * (valid[:-2] & valid[1:-1] & valid[2:]).to(torch.float32)
                        w3_sel, idx3 = torch.topk(w3_cand, k=min(mtp_cap, N_loc - 2), largest=True, sorted=False)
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
                        bf16_layer_views=opt.bf16_layer_views, w_ve_all_leaf=opt.w_ve_all_leaf,
                    )
                else:
                    h = model.hidden(ids, cos, sin, doc_keep, cu, mx, log_pos=log_pos, sink_local=sink_local)

                loss_main = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt, w_tot, a_mask,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_tgt, beta_conj_cur, True,
                )
                total_loss = loss_main
                if mtp_active:
                    W_det = opt.head_act.detach()
                    emb_det = model.embed.weight.detach()
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2)))
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:idx2.numel()],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                        )
                        total_loss = total_loss + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        z3 = mtp_mod.head3(
                            h.index_select(0, idx3),
                            emb_det.index_select(0, tgt.index_select(0, idx3)),
                            emb_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                        )
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:idx3.numel()],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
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
                        w_uvqk_leaf.grad = torch.cat([blk.w_u.weight.grad, blk.w_v.weight.grad, blk.w_q.weight.grad, blk.w_k.weight.grad], dim=0)
                        wo_leaf.grad = blk.w_o.weight.grad
                        if w_gu_leaf is not None and blk.mlp_dim > 0:
                            w_gu_leaf.grad = torch.cat([blk.w_gate.weight.grad, blk.w_up.weight.grad], dim=0)
                            w_down_leaf.grad = blk.w_down.weight.grad
                    if opt.w_ve_all_leaf is not None:
                        opt.w_ve_all_leaf.grad = torch.cat([blk.w_ve.weight.grad for blk in model.layers], dim=0)
                    for p in opt.muon_params:
                        p.grad = None

                st = opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=mom_cd_cur, batch_mult=batch_mult)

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

                if engram_opt is not None:
                    if lr_cur > 0.0:
                        engram_opt.step(peak_engram_lr * (lr_cur / max(1e-12, peak_lr)))
                    else:
                        engram_opt.clear_grads()

                if not use_direct_leaf:
                    opt.sync_fp32_to_model()
                return loss_main, st

            # Peak-Stage (T_3, B_3) Memory Guard for >=16L models when local_toks >= 65536
            if device.type == "cuda" and len(stages) >= 3 and ((stages[-1][1] // world) * stages[-1][0]) >= 65536:
                Tp, Bp, _ = stages[-1]
                N_pk = (Bp // world) * Tp
                step_down = False
                try:
                    torch.cuda.reset_peak_memory_stats(device)
                    syn_ids = torch.zeros(N_pk, dtype=torch.long, device=device)
                    syn_cu = torch.arange(0, N_pk + 1, Tp, dtype=torch.int32, device=device)
                    syn_pos = torch.arange(Tp, dtype=torch.long, device=device).repeat(Bp // world)
                    syn_dk = torch.ones(N_pk, dtype=torch.bool, device=device)
                    syn_dk[::Tp] = False
                    syn_cat = torch.full((N_pk,), 6, dtype=torch.uint8, device=device)
                    syn_val = torch.ones(N_pk, dtype=torch.bool, device=device)
                    run_step((syn_ids, syn_cu, Tp, syn_pos, syn_dk, syn_ids, syn_cat, syn_val), 0.0, 0.0, 1.0, 0.0, t_frac_cur=0.80)
                    del syn_ids, syn_cu, syn_pos, syn_dk, syn_cat, syn_val
                    torch.cuda.synchronize()
                    peak_gib = torch.cuda.max_memory_allocated(device) / float(1 << 30)
                    if peak_gib > 68.0:
                        step_down = True
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower():
                        step_down = True
                        torch.cuda.empty_cache()
                    else:
                        raise
                if use_ddp:
                    sd_t = torch.tensor([1 if step_down else 0], dtype=torch.int32, device=device)
                    dist.all_reduce(sd_t, op=dist.ReduceOp.MAX)
                    step_down = bool(int(sd_t.item()) > 0)
                if step_down and stages[-1][1] > B_final:
                    stages[-1] = (stages[-1][0], B_final, stages[-1][2])
                    if rank == 0:
                        print(f"[{spec['name']} mem_guard] stepped Stage-3 batch down to B={B_final}", flush=True)
                opt.zero_grads()
                if engram_opt is not None:
                    engram_opt.clear_grads()
                torch.cuda.empty_cache()

            cur_stage_idx = 0
            cur_T, cur_B, cur_end_frac = stages[0]
            base_bt = float(max(1, cur_T * cur_B))
            cur_batch_mult = 1.0
            loader = DS.StageLoader(
                toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                start_ep=ep_off, start_frac=0.0, bos_align=use_bos_align,
            )
            first_batch = loader.next(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            if use_ddp:
                dist.barrier()

            rem_weights = sum(s["budget_weight"] for s in member_specs[m_idx:])
            w_share = spec["budget_weight"] / max(1e-6, rem_weights)
            if is_speedrun:
                rem_total = max(8.0, (target_wall_s - post_cal_reserve_s) - (time.perf_counter() - t_wall0))
                budget_s = max(5.0, rem_total * w_share)
                if use_ddp:
                    bs_t = torch.tensor([budget_s], dtype=torch.float32, device=device)
                    dist.broadcast(bs_t, src=0)
                    budget_s = float(bs_t.item())
            else:
                used_clk = float(clock.total()) if m_idx > 0 else 0.0
                rem_total = max(8.0, (target_wall_s - post_cal_reserve_s) - used_clk) if args.max_steps == 0 else target_wall_s
                budget_s = max(5.0, rem_total * w_share)

            if rank == 0:
                n_params = sum(p.numel() for p in model.parameters())
                n_dense = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(
                    f"[member {m_idx+1}/{K} {spec['name']}] L={m_layers} D={m_hidden} mlp={m_mlp} "
                    f"params={n_params/1e6:.1f}M(dense={n_dense/1e6:.1f}M) surf={surf_stats} "
                    f"budget_s={budget_s:.1f}s stages={[(t, b, e) for (t, b, e) in stages]}",
                    flush=True,
                )

            t_loop0 = time.perf_counter()
            clk_base = float(clock.total()) if not is_speedrun else 0.0
            step = 0
            stage_steps = 0
            stage_start_s = 0.0
            total_tokens = 0
            stage_log = []
            ctrl_t = torch.zeros(2, dtype=torch.float32, device=device)
            elapsed_s = 0.0
            avg_dt = 0.08
            last_sync_step = 0
            last_sync_tot = 0.0
            model.train()

            while True:
                step += 1
                stage_steps += 1
                total_tokens += cur_B * cur_T
                batch_cur = first_batch if step == 1 else loader.next(device)
                if step == 1:
                    first_batch = None

                if not is_speedrun:
                    clock.start()

                if args.max_steps > 0:
                    t_frac_sched = (step - 0.5) / float(max(1, args.max_steps))
                else:
                    est_tot = last_sync_tot + (step - 1 - last_sync_step) * avg_dt
                    t_frac_sched = min(1.0, est_tot / max(1.0, budget_s))

                drop_cur = float(args.drop_p_init) * max(0.0, 1.0 - t_frac_sched / max(1e-6, float(args.drop_anneal_end)))
                model.set_drop_p(drop_cur)

                lr_cur, af_cur, mom_cd_cur = clock_wsd_schedule(
                    step=step, t_frac=t_frac_sched, peak_lr=peak_lr,
                    warmup_steps=args.warmup_steps, wsd_decay=args.wsd_decay,
                    min_lr_frac=args.min_lr_frac, anneal_start=args.anneal_start,
                    anneal_min=anneal_min, mom_cooldown=bool(args.mom_cooldown),
                    batch_mult=cur_batch_mult, stage_steps=stage_steps,
                    crit_batch_exp=args.crit_batch_exp, sde_ramp_steps=args.sde_ramp_steps,
                )
                adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
                loss, st = run_step(batch_cur, lr_cur, adam_lr_cur, af_cur, mom_cd_cur, t_frac_cur=t_frac_sched, batch_mult=cur_batch_mult)

                est_after = last_sync_tot + (step - last_sync_step) * avg_dt
                if is_speedrun:
                    near_boundary = (
                        step <= 4
                        or (step % 8 == 0)
                        or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                        or (args.max_steps == 0 and est_after >= max(0.0, budget_s - 20.0))
                    )
                    if near_boundary:
                        if args.max_steps == 0 and est_after >= max(0.0, budget_s - 2.0) and device.type == "cuda":
                            torch.cuda.synchronize()
                        if rank == 0:
                            now_loop = float(time.perf_counter() - t_loop0)
                            ctrl_t[0] = now_loop
                            ctrl_t[1] = 1.0 if (args.max_steps > 0 or now_loop < budget_s) else 0.0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        new_tot = float(ctrl_t[0].item())
                        go = bool(ctrl_t[1].item() > 0.5)
                        if step > last_sync_step:
                            avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                        last_sync_tot, last_sync_step, elapsed_s = new_tot, step, new_tot
                    else:
                        elapsed_s, go = est_after, True
                else:
                    go_clk = clock.stop()
                    near_boundary = (
                        step <= 4
                        or (step % 8 == 0)
                        or (not go_clk)
                        or (cur_stage_idx + 1 < len(stages) and abs(t_frac_sched - cur_end_frac) < 0.025)
                        or (args.max_steps == 0 and est_after >= max(0.0, budget_s - 24.0))
                    )
                    if near_boundary:
                        if rank == 0:
                            now_clk = float(clock.total()) - clk_base
                            ctrl_t[0] = now_clk
                            ctrl_t[1] = 1.0 if (go_clk and (args.max_steps > 0 or now_clk < budget_s)) else 0.0
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        new_tot = float(ctrl_t[0].item())
                        go = bool(ctrl_t[1].item() > 0.5)
                        if step > last_sync_step:
                            avg_dt = max(1e-4, (new_tot - last_sync_tot) / float(step - last_sync_step))
                        last_sync_tot, last_sync_step, elapsed_s = new_tot, step, new_tot
                    else:
                        elapsed_s, go = est_after, go_clk

                will_stop = (not go) or (args.max_steps > 0 and step >= args.max_steps)
                if bool(args.use_tail_ema) and (t_frac_sched >= float(args.tail_ema_start) or will_stop):
                    if (step % 4 == 0) or will_stop:
                        opt.update_tail_ema(decay=float(args.tail_ema_decay))
                        if engram_opt is not None:
                            engram_opt.update_tail_ema(decay=float(args.tail_ema_decay))

                if rank == 0 and (step == 1 or step % args.log_every == 0 or will_stop):
                    anll, acnt = args_stats_out
                    args_nll = float((anll / acnt.clamp(min=1.0)).item())
                    tot_r0 = float(time.perf_counter() - t_loop0) if is_speedrun else (float(clock.total()) - clk_base)
                    stg_dt = max(1e-6, tot_r0 - stage_start_s)
                    print(
                        f"[m{m_idx}] step={step:4d} stg={cur_stage_idx+1}({cur_T//1024 if cur_T>=1024 else cur_T}x{cur_B}) "
                        f"t={tot_r0:6.1f}s step_s={stg_dt/max(1,stage_steps):.4f}s "
                        f"tok/s={(stage_steps*cur_B*cur_T)/stg_dt/1e6:.2f}M loss={float(loss.item()):.4f} "
                        f"args_nll={args_nll:.4f} lr={lr_cur:.5f} drop={drop_cur:.3f} "
                        f"gn=({float(st['gnorm_muon']):.2f},{float(st['gnorm_head']):.2f})",
                        flush=True,
                    )

                if will_stop:
                    stg_dt = max(1e-6, elapsed_s - stage_start_s)
                    stage_log.append({
                        "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps,
                        "end_s": round(elapsed_s, 2), "step_s": round(stg_dt / max(1, stage_steps), 5),
                        "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                    })
                    break

                t_frac_next = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else (elapsed_s / max(1.0, budget_s))
                if cur_stage_idx + 1 < len(stages) and t_frac_next >= cur_end_frac:
                    if args.max_steps == 0 and not near_boundary:
                        if rank == 0:
                            ctrl_t[0] = float(time.perf_counter() - t_loop0) if is_speedrun else (float(clock.total()) - clk_base)
                        if use_ddp:
                            dist.broadcast(ctrl_t, src=0)
                        elapsed_s = float(ctrl_t[0].item())
                        last_sync_tot, last_sync_step = elapsed_s, step
                        t_frac_next = elapsed_s / max(1.0, budget_s)
                    if t_frac_next >= cur_end_frac:
                        ep_next, frac_next = loader.cursor_state(stage_steps)
                        stg_dt = max(1e-6, elapsed_s - stage_start_s)
                        stage_log.append({
                            "stage": cur_stage_idx + 1, "T": cur_T, "B": cur_B, "steps": stage_steps,
                            "end_s": round(elapsed_s, 2), "step_s": round(stg_dt / max(1, stage_steps), 5),
                            "tokens_per_s": int(round((stage_steps * cur_B * cur_T) / stg_dt)),
                        })
                        loader.stop()
                        cur_stage_idx += 1
                        cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                        cur_batch_mult = float(cur_T * cur_B) / base_bt
                        stage_steps = 0
                        stage_start_s = elapsed_s
                        loader = DS.StageLoader(
                            toks, cats_mmap, cur_T, cur_B, rank, world, m_seed + 1000,
                            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                            start_ep=ep_next, start_frac=frac_next, bos_align=use_bos_align,
                        )

            loader.stop()
            loader = None
            if device.type == "cuda":
                torch.cuda.synchronize()
            m_loop_s = float(time.perf_counter() - t_loop0)

            del ce_ws
            if mtp_ws is not None:
                del mtp_ws
            if mtp_mod is not None:
                del mtp_mod, mtp_opt, mtp_flat_buf, mtp_flat_views
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if not is_speedrun:
                clock.start()
            model.set_drop_p(0.0)
            model.eval()
            smoke_mode = 0 < args.max_steps <= 16
            cal_max_len = min(T_final, 2048) if smoke_mode else T_final
            win_row_nu, swa_info = evaluate_swa_2x2(
                model, opt, engram_opt, ctok, toks, cats_mmap, offs, swa_docs,
                device, rank, world, max_len=cal_max_len, shard_docs_lpt_fn=FP.shard_docs_lpt,
            )
            head_fisher = build_head_fisher_precond(win_row_nu, opt.cum_b2_head, prior_alpha=args.fisher_prior_alpha)
            fold_diff = model.fold_surface_into_embedding_()
            if not is_speedrun:
                clock.stop()

            del opt
            if engram_opt is not None:
                del engram_opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if K >= 2 and m_idx + 1 < K:
                model = model.cpu()
                head_fisher = head_fisher.cpu()
                try:
                    torch._dynamo.reset()
                except Exception:
                    pass
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            trained_members.append(model)
            trained_fishers.append(head_fisher)
            member_summaries.append({
                "name": spec["name"],
                "steps": step,
                "total_tokens": int(total_tokens),
                "loop_s": round(m_loop_s, 3),
                "mean_step_s": round(m_loop_s / max(1, step), 5),
                "tokens_per_s": int(round(total_tokens / max(1e-6, m_loop_s))),
                "stages": stage_log,
                "swa_2x2": swa_info,
                "surface_fold_max_diff": float(fold_diff),
                "engram_lut_stats": engram_lut_stats,
            })

        # 4. Reload All K Members onto Device & Run Joint Post-Training Calibration Stack
        if not is_speedrun:
            clock.start()
        for m_idx in range(K):
            trained_members[m_idx] = trained_members[m_idx].to(device)
            trained_members[m_idx].eval()
            trained_fishers[m_idx] = trained_fishers[m_idx].to(device=device, dtype=torch.float32)

        smoke_mode = 0 < args.max_steps <= 16
        cal_max_len = min(T_final, 2048) if smoke_mode else T_final
        role_tbl = M.build_vocab_role_tables(ctok, ctok.vocab_size, ctok.bos_id, ctok.eos_id)

        # Step 4A: Per-Member Analytical SwiGLU + Engram + Spherical 2TS/3TS TTT Calibration
        dyn_cfgs = []
        for m_idx in range(K):
            if args.dyn_eval and len(val_docs) > 0:
                d_cfg = TTT.calibrate_member_ttt(
                    trained_members[m_idx], ctok, toks, cats_mmap, offs, val_docs,
                    trained_fishers[m_idx], bij_lut_gpu, role_tbl,
                    device, rank, world, max_len=cal_max_len,
                )
            else:
                d_cfg = {"name": "static", "enabled": False, "chunk": 256}
            dyn_cfgs.append(d_cfg)
            if use_ddp:
                dist.barrier()

        m_ropes = [
            M.rope_tables(T_final, int(m.c.get("rope_dim", m.c["head_dim"] // 2)), m.c["rope_theta"], device)
            for m in trained_members
        ]

        @torch.no_grad()
        def _eval_member_1d(m_i: int, ids_1d: torch.Tensor, need_mid: bool = False):
            m_mod = trained_members[m_i]
            dcfg = dyn_cfgs[m_i]
            T_w = int(ids_1d.numel())
            cu_r, _, pos_r, dk_r = M.doc_boundaries_and_pos(ids_1d[None], eos_id=ctok.eos_id)
            cos_m = m_ropes[m_i][0].index_select(0, pos_r)
            sin_m = m_ropes[m_i][1].index_select(0, pos_r)
            lp_r = torch.log1p(pos_r.to(torch.float32) * (1.0 / 16.0))
            sl_r = (~dk_r) | (ids_1d == eot_id) if eot_id >= 0 else (~dk_r)
            act = M._M._dyn_active(dcfg, T_w)
            h_mid = None
            if act:
                w_th = float(dcfg.get("w_think_ident", 0.12))
                w_np, rst_np = M.compute_causal_role_and_reset(ids_1d.detach().cpu().tolist(), role_tbl, w_think_ident=w_th)
                w_tgt = torch.from_numpy(w_np).to(device=device, dtype=torch.float32)
                want_pre = (float(dcfg.get("eta_mlp", 0.0)) > 0.0) or (m_mod.use_engram and float(dcfg.get("eta_engram", 0.0)) > 0.0)
                if want_pre:
                    if need_mid:
                        h_s, h_mid, xm, hm, es, i4 = m_mod.hidden(
                            ids_1d, cos_m, sin_m, dk_r, cu_r, max(1, T_w),
                            log_pos=lp_r, sink_local=sl_r, return_last_pre_mlp=True, return_mid_hidden=True,
                        )
                    else:
                        h_s, xm, hm, es, i4 = m_mod.hidden(
                            ids_1d, cos_m, sin_m, dk_r, cu_r, max(1, T_w),
                            log_pos=lp_r, sink_local=sl_r, return_last_pre_mlp=True,
                        )
                    mlp_aux = (xm, hm, es, i4)
                else:
                    if need_mid:
                        h_s, h_mid = m_mod.hidden(
                            ids_1d, cos_m, sin_m, dk_r, cu_r, max(1, T_w), log_pos=lp_r, sink_local=sl_r, return_mid_hidden=True
                        )
                    else:
                        h_s = m_mod.hidden(ids_1d, cos_m, sin_m, dk_r, cu_r, max(1, T_w), log_pos=lp_r, sink_local=sl_r)
                    mlp_aux = None
                lg_m = TTT.eval_member_ttt_logits(
                    m_mod, h_s, ids_1d, w_tgt, w_np, rst_np, trained_fishers[m_i], dcfg, bij_lut=bij_lut_gpu, last_mlp_aux=mlp_aux
                )
            else:
                if need_mid:
                    h_s, h_mid = m_mod.hidden(
                        ids_1d, cos_m, sin_m, dk_r, cu_r, max(1, T_w), log_pos=lp_r, sink_local=sl_r, return_mid_hidden=True
                    )
                else:
                    h_s = m_mod.hidden(ids_1d, cos_m, sin_m, dk_r, cu_r, max(1, T_w), log_pos=lp_r, sink_local=sl_r)
                W_m = m_mod.lm_head.weight.to(h_s.dtype)
                lg_m = torch.empty((T_w, ctok.vocab_size), dtype=torch.float32, device=device)
                for a in range(0, T_w, 4096):
                    lg_m[a : a + 4096] = (h_s[a : a + 4096] @ W_m.t()).float()
            return lg_m, h_s.detach(), (h_mid.detach() if h_mid is not None else None)

        # Step 4B: Ensemble Probability Mixture Weights + Per-Member Temperatures
        if K >= 2 and len(val_docs) > 0:
            ens_info = TTT.calibrate_ensemble_weights(
                [lambda ids_t, m=m_i: _eval_member_1d(m, ids_t, False)[0] for m_i in range(K)],
                ctok, toks, cats_mmap, offs, val_docs, device, rank, world, max_len=cal_max_len,
            )
            ens_weights = [float(x) for x in ens_info["weights"]]
            ens_temps = [float(x) for x in ens_info["temps"]]
        else:
            ens_weights = [1.0 / float(K)] * K
            ens_temps = [1.0] * K
            ens_info = {"num_members": K, "weights": ens_weights, "temps": ens_temps}

        # Step 4C: Joint Multi-Trunk Dual-Depth 2-Stage Wolpert SessionPointer
        ptr_head = None
        ptr_info = {"status": "disabled"}
        if args.use_pointer and (len(wolpert_docs) > 0 or len(val_docs) > 0):
            ptr_dual = bool(args.ptr_dual_depth)
            d_ptr = (2 if ptr_dual else 1) * sum(int(m.c["hidden"]) for m in trained_members)
            eff_ptr_iters = min(8, int(args.ptr_iters)) if smoke_mode else int(args.ptr_iters)
            eff_wol_epochs = 1 if smoke_mode else int(args.ptr_wolpert_epochs)

            def _doc_prep_joint(ids_1d: torch.Tensor):
                h_list, lg_list = [], []
                for m_i in range(K):
                    lg_m, h_s, h_mid = _eval_member_1d(m_i, ids_1d, need_mid=ptr_dual)
                    h_list.append(h_s)
                    if ptr_dual and h_mid is not None:
                        h_list.append(h_mid)
                    lg_list.append(lg_m)
                h_joint = P.concat_norm_hidden(h_list, out_dtype=h_list[0].dtype)

                def _q_lp(ix: torch.Tensor):
                    if K == 1 and abs(ens_temps[0] - 1.0) < 1e-6:
                        return lg_list[0].index_select(0, ix), torch.zeros((len(ix), 1), dtype=torch.float32, device=device)
                    lp_q, jsd_q = TTT.combine_ensemble_logprobs(
                        [lg_list[m].index_select(0, ix) for m in range(K)],
                        weights=ens_weights, temps=ens_temps, compute_jsd=(K >= 2),
                    )
                    if jsd_q is None:
                        jsd_q = torch.zeros((len(ix), 1), dtype=torch.float32, device=device)
                    return lp_q, jsd_q

                return h_joint, _q_lp

            ptr_head, ptr_info = FP.fit_joint_pointer(
                d_in=d_ptr,
                seq_len=cal_max_len,
                doc_prep_fn=_doc_prep_joint,
                ctok=ctok,
                toks=toks,
                cats=cats_mmap,
                offs=offs,
                canon_lut=tagger.canon_lut,
                rank=rank,
                world=world,
                seed=args.seed,
                wolpert_docs=wolpert_docs,
                val_docs=val_docs,
                out_dir=args.out,
                device=device,
                n_stage1_iters=eff_ptr_iters,
                wolpert_epochs=eff_wol_epochs,
            )
            if use_ddp:
                dist.barrier()

        # Step 4D: <eos>-Safe Multi-Format RenderCopyV2 Calibration
        rc_head = None
        rc_info = {"status": "disabled"}
        if args.use_rendercopy and len(val_docs) > 0:
            w_pre_rc = M._M(
                trained_members, ctok, device, T_final,
                dyn_cfgs=dyn_cfgs, head_fishers=trained_fishers,
                ens_weights=ens_weights, ens_temps=ens_temps,
                pointer=ptr_head, rendercopy=None,
            )
            rc_head, rc_info = RC.calibrate_rendercopy(
                lambda ids_t: w_pre_rc._eval_row_1d(ids_t, ids_t.detach().cpu().tolist()),
                ctok, toks, cats_mmap, offs, val_docs,
                device, rank, world, args.out,
                max_len=cal_max_len,
                steps=(20 if smoke_mode else int(args.rc_steps)),
            )
            del w_pre_rc
            if use_ddp:
                dist.barrier()

        # Step 4E: End-to-End Full-Stack Causality Verification
        cau_diff = verify_full_stack_causality(
            trained_members, ctok, device, T_final, dyn_cfgs, trained_fishers, ens_weights, ens_temps, ptr_head, rc_head
        )
        if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
            if rc_head is not None:
                rc_head = None
                rc_p = os.path.join(args.out, "rendercopy.pt")
                if rank == 0 and os.path.exists(rc_p):
                    os.unlink(rc_p)
                cau_diff = verify_full_stack_causality(
                    trained_members, ctok, device, T_final, dyn_cfgs, trained_fishers, ens_weights, ens_temps, ptr_head, None
                )
            if not (math.isfinite(cau_diff) and cau_diff <= 1e-4):
                dyn_cfgs = [{"name": "static", "enabled": False, "chunk": 256} for _ in range(K)]
                cau_diff = verify_full_stack_causality(
                    trained_members, ctok, device, T_final, dyn_cfgs, trained_fishers, ens_weights, ens_temps, ptr_head, rc_head
                )

        if not is_speedrun:
            clock.stop()

        # 5. Tear down mmap & NCCL BEFORE Rank-0 Checkpoint I/O
        probe_counts_list = [int(x) for x in probe_counts.tolist()]
        del cats_mmap, toks
        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0 and retok_tmp_dir and os.path.isdir(retok_tmp_dir):
            shutil.rmtree(retok_tmp_dir, ignore_errors=True)
        retok_tmp_dir = None
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            tot_steps_all = sum(ms["steps"] for ms in member_summaries)
            tot_toks_all = sum(ms["total_tokens"] for ms in member_summaries)
            tot_wall = round(time.perf_counter() - t_wall0, 2)

            summary_payload = {
                "num_members": K,
                "total_steps": int(tot_steps_all),
                "total_tokens": int(tot_toks_all),
                "wall_s": tot_wall,
                "speedrun_mode": bool(is_speedrun),
                "causal_max_diff": float(cau_diff),
                "holdout_counts": {"wolpert": len(wolpert_docs), "val": len(val_docs), "swa": len(swa_docs)},
                "members": member_summaries,
                "ensemble_calibration": ens_info,
                "ptr_calibration": ptr_info,
                "rendercopy_calibration": rc_info,
                "selection": sel_stats,
                "probe_counts": probe_counts_list,
            }

            ens_json_path = os.path.join(args.out, "ensemble.json")
            if K == 1 and abs(ens_temps[0] - 1.0) < 1e-6:
                if os.path.exists(ens_json_path):
                    os.unlink(ens_json_path)
                torch.save(trained_members[0].state_dict(), os.path.join(args.out, "model.pt"))
                torch.save(trained_fishers[0].cpu(), os.path.join(args.out, "head_fisher.pt"))
                cfg_out = {
                    "model": trained_members[0].c,
                    "tokenizer_path": tok_src_path,
                    "dyn_eval": dyn_cfgs[0],
                    "train_summary": summary_payload,
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
            else:
                member_dirs = []
                for m_idx in range(K):
                    rel_d = f"member_{m_idx}"
                    m_dir = os.path.join(args.out, rel_d)
                    os.makedirs(m_dir, exist_ok=True)
                    torch.save(trained_members[m_idx].state_dict(), os.path.join(m_dir, "model.pt"))
                    torch.save(trained_fishers[m_idx].cpu(), os.path.join(m_dir, "head_fisher.pt"))
                    m_cfg_out = {
                        "model": trained_members[m_idx].c,
                        "tokenizer_path": tok_src_path,
                        "dyn_eval": dyn_cfgs[m_idx],
                        "member_summary": member_summaries[m_idx],
                    }
                    with open(os.path.join(m_dir, "config.json"), "w", encoding="utf-8") as f:
                        json.dump(m_cfg_out, f, indent=2)
                    member_dirs.append(rel_d)
                with open(ens_json_path, "w", encoding="utf-8") as f:
                    json.dump(
                        {"member_dirs": member_dirs, "weights": ens_weights, "temps": ens_temps, "seq_len": T_final},
                        f,
                        indent=2,
                    )
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "model": trained_members[0].c,
                            "tokenizer_path": tok_src_path,
                            "dyn_eval": dyn_cfgs[0],
                            "train_summary": summary_payload,
                        },
                        f,
                        indent=2,
                    )

            print(
                f"[done] K={K} steps={tot_steps_all} toks={tot_toks_all/1e9:.3f}B wall={tot_wall:.1f}s "
                f"cau={cau_diff:.2e} ens={ens_info} ptr={ptr_info} rc={rc_info}",
                flush=True,
            )
        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        if global_rank_env == 0 and retok_tmp_dir and os.path.isdir(retok_tmp_dir):
            shutil.rmtree(retok_tmp_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


def main():
    _run_main()


if __name__ == "__main__":
    main()
