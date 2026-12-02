"""2-Seed Repo-Disjoint `/data/train` Unseen-Repo `<tool_args>` BPB Single-Factor Ablation on Unlooped `Inkling2Mini` (`sr-12/exp06`).

Zero `/data/dev` access (`dev_access == 0`). Uses ONLY `/data/train` split strictly by `repo_key`:
  - Fits `MacroTikTok` (`vocab=4096`) with `SystemBodyMacro` and log-marginal `logit_bias` ONLY on training repositories,
  - Measures exact byte-normalized `<tool_args>` BPB on BOTH **unseen repositories** (primary generalization metric)
    and held-out **seen-repo windows** (memorization gap),
  - Tests 12 single-factor arms x 2 seeds (`[1337, 2027]` = 24 runs) on 2 forked CPU workers:
      B0_loop3_isowall     : 12L x 3-pass (block=3) stock at iso-wall step ratio (20 vs 48 steps, 15:40 UTC directive)
      B1_unloop12_stock    : 12L x 1-pass (block=6) stock unbiased, direction-tied head (48 steps)
      B2_unbiased_sc_bad   : B1 + naive unbiased Asym23 + emb_std=0.02 (reproduces +0.265 BPB sphere-AdamH ceiling)
      B3_asym23_prior_ind  : B1 + Asym23 + train-only marginal logit_bias + indep_head (still +0.126 BPB worse than B1 -> REJECT Asym23)
      B3b_nosc_prior       : B1 (no softcap) + train-only marginal logit_bias
      B3c_nosc_indep       : B1 (no softcap) + indep_head=True
      B4_nosc_dualsurf     : B1 (no softcap) + DualSurface (head_row_eq=0.15) + AdamC decoupled WD
      B5_nosc_smear        : B4 + <eos>-isolated AnchorSmear
      B6a_nosc_5ve_sparse  : B5 + sparse [V, kv_dim] MorphVE ("2,4,5,8,11") control
      B6b_nosc_lexmix_e3   : B5 + dense NorMuonH BoundaryLexMixV (lexmix_mode="every3", comp=True, bias=-1.5)
      B7a_unloop18_isowall : 18L x 1-pass (D=64, block=6) + B6b at iso-H100-wall step ratio (35 steps)
      B7b_wide12_isowall   : Wide-12L x 1-pass (D=80, I=240, hd=20, block=6) + B6b at iso-H100-wall steps (35 steps)
"""
import multiprocessing
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)

STAGE_DIR = "/workspace/exp06_inkling2_staging"
if STAGE_DIR not in sys.path:
    sys.path.insert(0, STAGE_DIR)

import lexical as LEX
import model as M
import optim_zero1 as OZ

DATA_NPZ = "/tmp/exp06_abl_data_sr12_w128.npz"
LN2 = math.log(2.0)
SEEDS = (1337, 2027)
INV_SQRT5 = 1.0 / math.sqrt(5.0)
_WORKER_GLOBAL = None

# Exact completed runs from identical code + DATA_NPZ in bpqpqe2je (reused without re-running)
PRECOMPUTED_RUNS = {
    ("B0_loop3_isowall", 1337): dict(arm="B0_loop3_isowall", seed=1337, steps=20, sec=140.2, unseen_raw=3.2532, unseen_tail=3.3151, unseen_pema=3.2566, seen_pema=2.9691),
    ("B0_loop3_isowall", 2027): dict(arm="B0_loop3_isowall", seed=2027, steps=20, sec=139.2, unseen_raw=3.1795, unseen_tail=3.2312, unseen_pema=3.1817, seen_pema=2.8081),
    ("B1_unloop12_stock", 1337): dict(arm="B1_unloop12_stock", seed=1337, steps=48, sec=68.9, unseen_raw=2.5999, unseen_tail=2.6232, unseen_pema=2.6027, seen_pema=1.9787),
    ("B1_unloop12_stock", 2027): dict(arm="B1_unloop12_stock", seed=2027, steps=48, sec=57.6, unseen_raw=2.5422, unseen_tail=2.5589, unseen_pema=2.5438, seen_pema=1.9840),
    ("B2_unbiased_sc_bad", 1337): dict(arm="B2_unbiased_sc_bad", seed=1337, steps=48, sec=67.6, unseen_raw=2.8483, unseen_tail=2.8762, unseen_pema=2.8510, seen_pema=2.4283),
    ("B2_unbiased_sc_bad", 2027): dict(arm="B2_unbiased_sc_bad", seed=2027, steps=48, sec=58.1, unseen_raw=2.8234, unseen_tail=2.8463, unseen_pema=2.8256, seen_pema=2.4110),
    ("B3_asym23_prior_ind", 1337): dict(arm="B3_asym23_prior_ind", seed=1337, steps=48, sec=48.9, unseen_raw=2.7030, unseen_tail=2.7204, unseen_pema=2.7046, seen_pema=2.0420),
    ("B3_asym23_prior_ind", 2027): dict(arm="B3_asym23_prior_ind", seed=2027, steps=2027 if False else 48, sec=100.0, unseen_raw=2.6918, unseen_tail=2.7051, unseen_pema=2.6936, seen_pema=2.0589),
    ("B3b_nosc_prior", 1337): dict(arm="B3b_nosc_prior", seed=1337, steps=48, sec=153.6, unseen_raw=2.6614, unseen_tail=2.6732, unseen_pema=2.6636, seen_pema=1.9367),
    ("B3b_nosc_prior", 2027): dict(arm="B3b_nosc_prior", seed=2027, steps=48, sec=151.1, unseen_raw=2.5878, unseen_tail=2.5951, unseen_pema=2.5892, seen_pema=1.9711),
    ("B3c_nosc_indep", 1337): dict(arm="B3c_nosc_indep", seed=1337, steps=48, sec=130.9, unseen_raw=2.5995, unseen_tail=2.6182, unseen_pema=2.6011, seen_pema=1.9320),
    ("B3c_nosc_indep", 2027): dict(arm="B3c_nosc_indep", seed=2027, steps=48, sec=133.4, unseen_raw=2.6002, unseen_tail=2.6271, unseen_pema=2.6034, seen_pema=1.9913),
    ("B4_nosc_dualsurf", 1337): dict(arm="B4_nosc_dualsurf", seed=1337, steps=48, sec=81.8, unseen_raw=2.5874, unseen_tail=2.6134, unseen_pema=2.5902, seen_pema=1.9449),
    ("B4_nosc_dualsurf", 2027): dict(arm="B4_nosc_dualsurf", seed=2027, steps=48, sec=83.0, unseen_raw=2.5407, unseen_tail=2.5665, unseen_pema=2.5436, seen_pema=1.9505),
    ("B5_nosc_smear", 1337): dict(arm="B5_nosc_smear", seed=1337, steps=48, sec=79.1, unseen_raw=2.5851, unseen_tail=2.6156, unseen_pema=2.5876, seen_pema=1.9402),
    ("B5_nosc_smear", 2027): dict(arm="B5_nosc_smear", seed=2027, steps=48, sec=78.1, unseen_raw=2.5604, unseen_tail=2.5845, unseen_pema=2.5635, seen_pema=1.9723),
    ("B6a_nosc_5ve_sparse", 1337): dict(arm="B6a_nosc_5ve_sparse", seed=1337, steps=48, sec=79.6, unseen_raw=2.5827, unseen_tail=2.6119, unseen_pema=2.5851, seen_pema=1.9323),
    ("B6a_nosc_5ve_sparse", 2027): dict(arm="B6a_nosc_5ve_sparse", seed=2027, steps=48, sec=80.4, unseen_raw=2.5543, unseen_tail=2.5800, unseen_pema=2.5572, seen_pema=1.9667),
    ("B6b_nosc_lexmix_e3", 1337): dict(arm="B6b_nosc_lexmix_e3", seed=1337, steps=48, sec=78.2, unseen_raw=2.5820, unseen_tail=2.6044, unseen_pema=2.5838, seen_pema=1.9350),
    ("B6b_nosc_lexmix_e3", 2027): dict(arm="B6b_nosc_lexmix_e3", seed=2027, steps=48, sec=78.9, unseen_raw=2.5383, unseen_tail=2.5623, unseen_pema=2.5407, seen_pema=1.9544),
    ("B7a_unloop18_isowall", 1337): dict(arm="B7a_unloop18_isowall", seed=1337, steps=35, sec=67.1, unseen_raw=2.7240, unseen_tail=2.7670, unseen_pema=2.7278, seen_pema=2.1912),
    ("B7a_unloop18_isowall", 2027): dict(arm="B7a_unloop18_isowall", seed=2027, steps=35, sec=65.3, unseen_raw=2.6565, unseen_tail=2.6910, unseen_pema=2.6600, seen_pema=2.0865),
    ("B7b_wide12_isowall", 1337): dict(arm="B7b_wide12_isowall", seed=1337, steps=35, sec=51.2, unseen_raw=2.6506, unseen_tail=2.6841, unseen_pema=2.6534, seen_pema=2.1070),
    ("B7b_wide12_isowall", 2027): dict(arm="B7b_wide12_isowall", seed=2027, steps=35, sec=49.8, unseen_raw=2.6383, unseen_tail=2.6658, unseen_pema=2.6413, seen_pema=2.0361),
}

ARMS = [
    dict(
        name="B0_loop3_isowall",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=3, loop_passes=3, steps=20,
        logit_softcap=False, use_logit_bias=False, indep_head=False, embed_init_std=0.0,
        dualsurf=False, head_row_eq=0.0, adamc_wd=False,
        ve_layers="", ve_dualsurf=False, lexmix_mode="none", ve_comp=False, ve_bias=0.0, smear=False,
    ),
    dict(
        name="B1_unloop12_stock",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=False, use_logit_bias=False, indep_head=False, embed_init_std=0.0,
        dualsurf=False, head_row_eq=0.0, adamc_wd=False,
        ve_layers="", ve_dualsurf=False, lexmix_mode="none", ve_comp=False, ve_bias=0.0, smear=False,
    ),
    dict(
        name="B2_unbiased_sc_bad",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=True, use_logit_bias=False, indep_head=False, embed_init_std=0.02,
        dualsurf=False, head_row_eq=0.0, adamc_wd=False,
        ve_layers="", ve_dualsurf=False, lexmix_mode="none", ve_comp=False, ve_bias=0.0, smear=False,
    ),
    dict(
        name="B3_asym23_prior_ind",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=True, use_logit_bias=True, indep_head=True, embed_init_std=0.0,
        dualsurf=False, head_row_eq=0.0, adamc_wd=False,
        ve_layers="", ve_dualsurf=False, lexmix_mode="none", ve_comp=False, ve_bias=0.0, smear=False,
    ),
    dict(
        name="B3b_nosc_prior",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=False, use_logit_bias=True, indep_head=False, embed_init_std=0.0,
        dualsurf=False, head_row_eq=0.0, adamc_wd=False,
        ve_layers="", ve_dualsurf=False, lexmix_mode="none", ve_comp=False, ve_bias=0.0, smear=False,
    ),
    dict(
        name="B3c_nosc_indep",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=False, use_logit_bias=False, indep_head=True, embed_init_std=0.0,
        dualsurf=False, head_row_eq=0.0, adamc_wd=False,
        ve_layers="", ve_dualsurf=False, lexmix_mode="none", ve_comp=False, ve_bias=0.0, smear=False,
    ),
    dict(
        name="B4_nosc_dualsurf",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=False, use_logit_bias=False, indep_head=False, embed_init_std=0.0,
        dualsurf=True, head_row_eq=0.15, adamc_wd=True,
        ve_layers="", ve_dualsurf=False, lexmix_mode="none", ve_comp=False, ve_bias=0.0, smear=False,
    ),
    dict(
        name="B5_nosc_smear",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=False, use_logit_bias=False, indep_head=False, embed_init_std=0.0,
        dualsurf=True, head_row_eq=0.15, adamc_wd=True,
        ve_layers="", ve_dualsurf=False, lexmix_mode="none", ve_comp=False, ve_bias=0.0, smear=True,
    ),
    dict(
        name="B6a_nosc_5ve_sparse",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=False, use_logit_bias=False, indep_head=False, embed_init_std=0.0,
        dualsurf=True, head_row_eq=0.15, adamc_wd=True,
        ve_layers="2,4,5,8,11", ve_dualsurf=True, lexmix_mode="none", ve_comp=False, ve_bias=0.0, smear=True,
    ),
    dict(
        name="B6b_nosc_lexmix_e3",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=False, use_logit_bias=False, indep_head=False, embed_init_std=0.0,
        dualsurf=True, head_row_eq=0.15, adamc_wd=True,
        ve_layers="", ve_dualsurf=False, lexmix_mode="every3", ve_comp=True, ve_bias=-1.5, smear=True,
    ),
    dict(
        name="B6c_nosc_lexmix_nosmr",
        layers=12, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=48,
        logit_softcap=False, use_logit_bias=False, indep_head=False, embed_init_std=0.0,
        dualsurf=True, head_row_eq=0.15, adamc_wd=True,
        ve_layers="", ve_dualsurf=False, lexmix_mode="every3", ve_comp=True, ve_bias=-1.5, smear=False,
    ),
    dict(
        name="B7a_unloop18_isowall",
        layers=18, hidden=64, inter=192, head_dim=16, block_ar=6, loop_passes=1, steps=35,
        logit_softcap=False, use_logit_bias=False, indep_head=False, embed_init_std=0.0,
        dualsurf=True, head_row_eq=0.15, adamc_wd=True,
        ve_layers="", ve_dualsurf=False, lexmix_mode="every3", ve_comp=True, ve_bias=-1.5, smear=True,
    ),
    dict(
        name="B7b_wide12_isowall",
        layers=12, hidden=80, inter=240, head_dim=20, block_ar=6, loop_passes=1, steps=35,
        logit_softcap=False, use_logit_bias=False, indep_head=False, embed_init_std=0.0,
        dualsurf=True, head_row_eq=0.15, adamc_wd=True,
        ve_layers="", ve_dualsurf=False, lexmix_mode="every3", ve_comp=True, ve_bias=-1.5, smear=True,
    ),
]


def _direct_static_sconv(x, conv_w, same1, same2, same3, doc_start=None):
    N = x.shape[0]
    xf = x.float()
    w = conv_w.squeeze(1).float()
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * INV_SQRT5).to(x.dtype)


def _direct_dynamic_sconv(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads: int):
    N, C = x.shape
    dt = torch.bfloat16 if (x.is_cuda or os.environ.get("NANOTB_CPU_BF16_TEST") == "1") else x.dtype
    dyn_w = F.linear(dyn_in.to(dt), w_proj.to(dt)).float().view(N, num_heads, 1, 4)
    xf = x.float()
    hd = C // num_heads
    st_w = static_w3.squeeze(1).float().t().view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


def _make_fast_batched_ref(T_row: int):
    state = {}

    def _set_cu(cu_seqlens, N, H, window, rel_ext, dev):
        B_cur = N // T_row
        idx = torch.arange(N, device=dev, dtype=torch.int32)
        seg = torch.searchsorted(cu_seqlens[1:], idx, right=True)
        row_off = (torch.arange(B_cur, device=dev, dtype=torch.int32)[:, None] * T_row).expand(B_cur, T_row).reshape(-1)
        doc_start = (cu_seqlens[seg] - row_off).view(B_cur, T_row)
        t_idx = torch.arange(T_row, device=dev, dtype=torch.int32)
        dist = t_idx[:, None] - t_idx[None, :]
        g_idx = dist.clamp(0, rel_ext - 1).view(1, 1, T_row, T_row).expand(B_cur, H, T_row, T_row)
        rel_out = (dist < 0) | (dist >= rel_ext)
        inv_full = (dist[None, :, :] < 0) | (t_idx[None, None, :] < doc_start[:, :, None])
        inv_slide = inv_full | (dist[None, :, :] >= window)
        state["key"] = (cu_seqlens.data_ptr(), N, H, window, rel_ext)
        state["vals"] = (B_cur, g_idx, rel_out, inv_full.unsqueeze(1), inv_slide.unsqueeze(1))

    def fast_ref(q, k, v, rel_states, rel_proj_w, sinks, cu_seqlens, is_sliding, window, rel_ext):
        N, H, hd = q.shape
        key = (cu_seqlens.data_ptr(), N, H, window, rel_ext)
        if state.get("key") != key:
            _set_cu(cu_seqlens, N, H, window, rel_ext, q.device)
        B_cur, g_idx, rel_out, inv_full, inv_slide = state["vals"]
        KV = k.shape[1]
        rep = H // KV
        scale = hd ** -0.5
        rl = F.linear(rel_states.float(), rel_proj_w.float()).view(B_cur, T_row, H, rel_ext).permute(0, 2, 1, 3)
        pos_bias = rl.gather(-1, g_idx).masked_fill(rel_out, 0.0)
        qs = q.float().view(B_cur, T_row, H, hd).permute(0, 2, 1, 3)
        ks = k.float().repeat_interleave(rep, dim=1).view(B_cur, T_row, H, hd).permute(0, 2, 3, 1)
        vs = v.float().repeat_interleave(rep, dim=1).view(B_cur, T_row, H, hd).permute(0, 2, 1, 3)
        scores = torch.matmul(qs, ks) * scale + pos_bias
        scores = scores.masked_fill(inv_slide if is_sliding else inv_full, float("-inf"))
        s_col = sinks.float().view(B_cur, T_row, H, 1).permute(0, 2, 1, 3)
        probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :-1]
        out = torch.matmul(probs, vs).permute(0, 2, 1, 3).reshape(N, H, hd)
        return out.to(q.dtype)

    return fast_ref


def make_cfg(V: int, bos_id: int, eos_id: int, arm: dict) -> dict:
    L = int(arm["layers"])
    hd = int(arm["head_dim"])
    return dict(
        vocab=V,
        bos_id=bos_id,
        eos_id=eos_id,
        hidden=int(arm["hidden"]),
        inter=int(arm["inter"]),
        layers=L,
        heads=4,
        kv_heads=2,
        head_dim=hd,
        seq_len=128,
        sliding_window_size=48,
        d_rel=8,
        rel_extent=48,
        sconv_kernel_size=4,
        sconv_init_std=0.02,
        qk_l2_clip_threshold=2.0 * math.sqrt(float(hd)),
        rel_l2_clip_threshold=2.0 * math.sqrt(8.0),
        log_scaling_n_floor=8192,
        log_scaling_alpha=0.1,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        full_attn_every=6,
        n_layers_per_attn_res_block=int(arm["block_ar"]),
        loop_start=L // 4,
        loop_end=(3 * L) // 4,
        loop_num_passes=int(arm["loop_passes"]),
        loop_gate_rank=16,
        checkpoint_loop=False,
        split_checkpoint_loop=False,
        embed_init_std=float(arm["embed_init_std"]),
        indep_head=bool(arm["indep_head"]),
        ve_layers=str(arm["ve_layers"]),
        ve_dualsurf=bool(arm["ve_dualsurf"]),
        lexmix_mode=str(arm["lexmix_mode"]),
        ve_complementary=bool(arm["ve_comp"]),
        ve_gate_init_bias=float(arm["ve_bias"]),
        use_smear=bool(arm["smear"]),
        logit_softcap=bool(arm["logit_softcap"]),
        use_logit_bias=bool(arm["use_logit_bias"]),
        eps=1e-6,
    )


def _worker_task(item):
    arm, seed = item
    torch.set_num_threads(1)
    D, V, bos_id, eos_id, train_logit_bias = _WORKER_GLOBAL
    cfg = make_cfg(V, bos_id, eos_id, arm)
    torch.manual_seed(seed)
    m = M.Inkling2Mini(cfg)
    m.init_weights(seed)
    if arm["use_logit_bias"]:
        m.set_logit_bias(train_logit_bias)
    sr = torch.from_numpy(D["surface_rows"]).long()
    if arm["dualsurf"]:
        m.surface_rows = sr
        m.head_surface_rows = sr.clone()
        LEX.zero_non_owner_(m.embed.weight, sr)
        if m.ve_embeds is not None and arm["ve_dualsurf"]:
            for vt in m.ve_embeds:
                LEX.zero_non_owner_(vt.weight, sr)
        LEX.zero_non_owner_(m.lm_head.weight, sr)

    steps = int(arm["steps"])
    opt = OZ.GenericZeRO1MuonH(
        m, rank=0, world=1,
        head_row_eq=float(arm["head_row_eq"]),
        adamc_wd=bool(arm["adamc_wd"]),
        mom_warm_steps=max(6, steps // 5),
    )
    g_head_pad = torch.zeros_like(opt.head_act_pad)

    rng = np.random.default_rng(seed + 99)
    n_tr = len(D["tr_ids"])
    batch_sz = 4
    width_scale = math.sqrt(64.0 / float(cfg["hidden"]))
    peak_lr = 0.022 * width_scale
    peak_adam_lr = 0.006 * width_scale
    anneal_start = 0.70
    pema_start_step = max(1, int(round(steps * anneal_start)))
    min_lr_frac = 0.08

    t0 = time.perf_counter()
    for st in range(1, steps + 1):
        tf = st / float(steps)
        if tf < 0.08:
            ratio = tf / 0.08
        elif tf <= anneal_start:
            ratio = 1.0
        else:
            u = (tf - anneal_start) / (1.0 - anneal_start)
            ratio = 1.0 - (1.0 - min_lr_frac) * u
        lr_cur = peak_lr * ratio
        adam_lr_cur = peak_adam_lr * ratio

        idx = rng.integers(0, n_tr, size=batch_sz)
        b_ids = torch.from_numpy(D["tr_ids"][idx])
        B, T = b_ids.shape
        cu, mx = M.doc_boundaries(b_ids, eos_id=eos_id)

        opt.zero_grads()
        m.train()
        h = m.hidden(b_ids.reshape(-1), cu, mx)
        h_2d = h.view(B, T, -1)[:, :-1].reshape(-1, cfg["hidden"])
        tgt = b_ids[:, 1:].reshape(-1)
        w = m.lm_head.weight
        if m.head_surface_rows is not None:
            w = LEX.compose_vocab(w, m.head_surface_rows)
        logits = F.linear(h_2d, w)
        if cfg["logit_softcap"]:
            logits = M.softcap_logits(logits, m.logit_bias)
        else:
            logits = logits.float()
            if m.logit_bias is not None:
                logits = logits + m.logit_bias
        loss = F.cross_entropy(logits, tgt)
        loss.backward()
        g_head_pad[:V].copy_(m.lm_head.weight.grad)
        opt.step(lr_cur, adam_lr_cur, g_head_pad, [], wd_mult=ratio, r_mult=1.0)

        if st >= pema_start_step:
            opt.update_swa("tail")
            t_rel = float(st - pema_start_step + 1) / float(max(1, steps - pema_start_step + 1))
            opt.update_pema(t_rel, gamma=6.94)

    @torch.no_grad()
    def _eval_bpb(ids_np, mask_np, bytes_np):
        m.eval()
        w_eval = opt.head_act
        tot_nll = 0.0
        for i0 in range(0, len(ids_np), 8):
            b_ids = torch.from_numpy(ids_np[i0:i0 + 8])
            B, T = b_ids.shape
            cu, mx = M.doc_boundaries(b_ids, eos_id=eos_id)
            h = m.hidden(b_ids.reshape(-1), cu, mx).view(B, T, -1)[:, :-1, :]
            logits = F.linear(h.reshape(-1, cfg["hidden"]), w_eval)
            if cfg["logit_softcap"]:
                logits = M.softcap_logits(logits, m.logit_bias)
            else:
                logits = logits.float()
                if m.logit_bias is not None:
                    logits = logits + m.logit_bias
            nll = F.cross_entropy(
                logits,
                b_ids[:, 1:].reshape(-1),
                reduction="none",
            ).view(B, T - 1)
            ta_m = torch.from_numpy(mask_np[i0:i0 + 8])
            tot_nll += float(nll[ta_m].sum().item())
        tot_bytes = float(bytes_np.sum())
        return tot_nll / (tot_bytes * LN2)

    out = {"arm": arm["name"], "seed": seed, "steps": steps, "sec": round(time.perf_counter() - t0, 1)}
    for mode in ("raw", "tail", "pema"):
        opt.sync_fp32_to_model(mode, reproject_sphere=(mode != "raw"))
        out[f"unseen_{mode}"] = _eval_bpb(D["uv_ids"], D["uv_m"], D["uv_b"])
        out[f"seen_{mode}"] = _eval_bpb(D["sv_ids"], D["sv_m"], D["sv_b"])
    opt.sync_fp32_to_model("raw", reproject_sphere=False)
    print(
        f"[done] {arm['name']:<20} seed={seed} steps={steps:2d} ({out['sec']:5.1f}s): "
        f"unseen_raw={out['unseen_raw']:.4f} unseen_tail={out['unseen_tail']:.4f} "
        f"unseen_pema={out['unseen_pema']:.4f} seen_pema={out['seen_pema']:.4f}",
        flush=True,
    )
    return out


def main():
    global _WORKER_GLOBAL
    t0 = time.perf_counter()
    raw = np.load(DATA_NPZ)
    V, bos_id, eos_id = [int(x) for x in raw["meta"]]
    D = {k: raw[k] for k in ("surface_rows", "tr_ids", "tr_m", "tr_b", "uv_ids", "uv_m", "uv_b", "sv_ids", "sv_m", "sv_b")}
    win_len = int(D["tr_ids"].shape[1])

    counts = np.bincount(D["tr_ids"].reshape(-1), minlength=V).astype(np.float64)
    b_np = np.log(counts + 1.0)
    b_np = (b_np - b_np.mean()).astype(np.float32)
    train_logit_bias = torch.from_numpy(b_np)

    M.static_sconv = _direct_static_sconv
    M.dynamic_sconv = _direct_dynamic_sconv
    M.inkling_attn_ref = _make_fast_batched_ref(win_len)
    _WORKER_GLOBAL = (D, V, bos_id, eos_id, train_logit_bias)

    res = []
    todo = []
    for arm in ARMS:
        for seed in SEEDS:
            key = (arm["name"], seed)
            if key in PRECOMPUTED_RUNS:
                r = PRECOMPUTED_RUNS[key]
                print(
                    f"[cached] {r['arm']:<20} seed={seed} steps={r['steps']:2d}: "
                    f"unseen_pema={r['unseen_pema']:.4f} seen_pema={r['seen_pema']:.4f}",
                    flush=True,
                )
                res.append(r)
            else:
                todo.append((arm, seed))

    t_all = time.perf_counter()
    mp_ctx = multiprocessing.get_context("fork")
    with mp_ctx.Pool(processes=2) as pool:
        for r in pool.imap(_worker_task, todo):
            res.append(r)
    print(f"\nAll {len(todo)} remaining runs finished in {time.perf_counter() - t_all:.1f}s wall!", flush=True)

    by_arm = {}
    for r in res:
        by_arm.setdefault(r["arm"], {})[r["seed"]] = r

    print("\n=== 2-SEED REPO-DISJOINT UNSEEN-REPO `<tool_args>` BPB ON UNLOOPED INKLING2MINI (`sr-12/exp06`) ===")
    hdr = (
        f"{'Arm':<20} | {'St':>2} | {'Unseen raw':>10} | {'Unseen tail':>11} | {'Unseen PEMA':>11} | "
        f"{'Seen PEMA':>9} | {'Gap(U-S)':>8} | {'s1337/s2027 PEMA':>27}"
    )
    print(hdr)
    print("-" * len(hdr))
    base_pema = 0.0
    for arm in ARMS:
        nm = arm["name"]
        r0, r1 = by_arm[nm][SEEDS[0]], by_arm[nm][SEEDS[1]]
        u_raw = 0.5 * (r0["unseen_raw"] + r1["unseen_raw"])
        u_tail = 0.5 * (r0["unseen_tail"] + r1["unseen_tail"])
        u_pema = 0.5 * (r0["unseen_pema"] + r1["unseen_pema"])
        s_pema = 0.5 * (r0["seen_pema"] + r1["seen_pema"])
        if nm == "B1_unloop12_stock":
            base_pema = u_pema
        d_str = f"({u_pema - base_pema:+.4f})" if base_pema > 0 else "(vs B1)"
        print(
            f"{nm:<20} | {r0['steps']:2d} | {u_raw:10.4f} | {u_tail:11.4f} | {u_pema:11.4f} | "
            f"{s_pema:9.4f} | {u_pema - s_pema:+8.4f} | {r0['unseen_pema']:.4f}/{r1['unseen_pema']:.4f} {d_str}"
        )


if __name__ == "__main__":
    main()
