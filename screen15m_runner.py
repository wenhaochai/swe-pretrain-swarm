"""[B][15m] 8-Arm Controlled `/data/train/extra/` Curation, Schema-Normalization, Multilingual Balance & WSD Cooldown Screen (`exp07`) for sr-42.

Runs 8 independent single-GPU (world=1) arms in parallel on GPUs 0..7 inside one <=900s job:
  - Arm 0: arm0_sub10_only        (0% extra, ~5.0x multi-epoch target-only control)
  - Arm 1: arm1_naive_87_ab_raw   (87% constant unfiltered a+b1..b5 — reproduces owner naive baseline)
  - Arm 2: arm2_curated_ab_const  (75% constant res=1 <think> a+b1/b4/b3; isolates curation vs arm1)
  - Arm 3: arm3_curated_ab_wsd    (75% curated a+b1/b4/b3 for t<0.74 -> 100% target; isolates WSD anneal vs arm2)
  - Arm 4: arm4_a_only_wsd        (75% extra/a ONLY for t<0.74 -> 100% target; isolates extra/a purity vs arm3)
  - Arm 5: arm5_ab_cnorm_wsd      (75% a+b_good+schema-norm c11/c12/c8 for t<0.74 -> 100% target; isolates c_norm vs arm3)
  - Arm 6: arm6_ml_stride_wsd     (75% a+b_ml+c_ml multilingual-balanced for t<0.74 -> 100% target; isolates ML balance vs arm5)
  - Arm 7: arm7_full_1msqrt_bema  (a+b_ml+c_ml, 0.80->0.00 linear ramp [0.55..0.82] + 1-sqrt D2Z + cd_b2=0.992 + Sphere-BEMA + TwinRotate)

Strictly Rule-1 compliant (pure static causal LM, zero pointer/copy-mixer/TTA) and strictly train-only
(`val_repo_keys` excluded from every extra/ pool for 100% repo-disjoint internal validation).
"""

import collections
import datetime
import json
import math
import os
import pickle
import shutil
import time
import traceback
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import extra_pool_builder as EP
import group_b_utils as GB
import model as M
import optim_zero1 as OZ
import post_stack as PS


ARM_SPECS = [
    {
        "arm_id": 0,
        "name": "arm0_sub10_only",
        "extra_pools": [],
        "extra_frac": 0.0,
        "anneal_start": 1.01,
        "anneal_end": 1.01,
        "lr_shape": "linear",
        "wsd_decay": 0.78,
        "min_lr_frac": 0.015,
        "cd_b2_max": 0.0,
        "cd_b2_start": 0.75,
        "sphere_bema": False,
        "ctx_ent": False,
        "twin_rotate": False,
        "zero_sys_after_step": 64,
        "anneal_min_override": -1.0,
        "anneal_min_dead": 0.25,
        "fball_final_scale": 1.0,
    },
    {
        "arm_id": 1,
        "name": "arm1_naive_87_ab_raw",
        "extra_pools": ["ab_raw"],
        "extra_frac": 0.87,
        "anneal_start": 1.01,
        "anneal_end": 1.01,
        "lr_shape": "linear",
        "wsd_decay": 0.78,
        "min_lr_frac": 0.015,
        "cd_b2_max": 0.0,
        "cd_b2_start": 0.75,
        "sphere_bema": False,
        "ctx_ent": False,
        "twin_rotate": False,
        "zero_sys_after_step": 64,
        "anneal_min_override": -1.0,
        "anneal_min_dead": 0.25,
        "fball_final_scale": 1.0,
    },
    {
        "arm_id": 2,
        "name": "arm2_curated_ab_const",
        "extra_pools": ["a", "b_good_seq"],
        "extra_frac": 0.75,
        "anneal_start": 1.01,
        "anneal_end": 1.01,
        "lr_shape": "linear",
        "wsd_decay": 0.78,
        "min_lr_frac": 0.015,
        "cd_b2_max": 0.0,
        "cd_b2_start": 0.75,
        "sphere_bema": False,
        "ctx_ent": False,
        "twin_rotate": False,
        "zero_sys_after_step": 64,
        "anneal_min_override": -1.0,
        "anneal_min_dead": 0.25,
        "fball_final_scale": 1.0,
    },
    {
        "arm_id": 3,
        "name": "arm3_curated_ab_wsd",
        "extra_pools": ["a", "b_good_seq"],
        "extra_frac": 0.75,
        "anneal_start": 0.74,
        "anneal_end": 0.74,
        "lr_shape": "linear",
        "wsd_decay": 0.78,
        "min_lr_frac": 0.015,
        "cd_b2_max": 0.0,
        "cd_b2_start": 0.75,
        "sphere_bema": False,
        "ctx_ent": False,
        "twin_rotate": False,
        "zero_sys_after_step": 64,
        "anneal_min_override": -1.0,
        "anneal_min_dead": 0.25,
        "fball_final_scale": 1.0,
    },
    {
        "arm_id": 4,
        "name": "arm4_a_only_wsd",
        "extra_pools": ["a"],
        "extra_frac": 0.75,
        "anneal_start": 0.74,
        "anneal_end": 0.74,
        "lr_shape": "linear",
        "wsd_decay": 0.78,
        "min_lr_frac": 0.015,
        "cd_b2_max": 0.0,
        "cd_b2_start": 0.75,
        "sphere_bema": False,
        "ctx_ent": False,
        "twin_rotate": False,
        "zero_sys_after_step": 64,
        "anneal_min_override": -1.0,
        "anneal_min_dead": 0.25,
        "fball_final_scale": 1.0,
    },
    {
        "arm_id": 5,
        "name": "arm5_ab_cnorm_wsd",
        "extra_pools": ["a", "b_good_seq", "c_norm_seq"],
        "extra_frac": 0.75,
        "anneal_start": 0.74,
        "anneal_end": 0.74,
        "lr_shape": "linear",
        "wsd_decay": 0.78,
        "min_lr_frac": 0.015,
        "cd_b2_max": 0.0,
        "cd_b2_start": 0.75,
        "sphere_bema": False,
        "ctx_ent": False,
        "twin_rotate": False,
        "zero_sys_after_step": 64,
        "anneal_min_override": -1.0,
        "anneal_min_dead": 0.25,
        "fball_final_scale": 1.0,
    },
    {
        "arm_id": 6,
        "name": "arm6_ml_stride_wsd",
        "extra_pools": ["a", "b_good_ml", "c_norm_ml"],
        "extra_frac": 0.75,
        "anneal_start": 0.74,
        "anneal_end": 0.74,
        "lr_shape": "linear",
        "wsd_decay": 0.78,
        "min_lr_frac": 0.015,
        "cd_b2_max": 0.0,
        "cd_b2_start": 0.75,
        "sphere_bema": False,
        "ctx_ent": False,
        "twin_rotate": False,
        "zero_sys_after_step": 64,
        "anneal_min_override": -1.0,
        "anneal_min_dead": 0.25,
        "fball_final_scale": 1.0,
    },
    {
        "arm_id": 7,
        "name": "arm7_full_1msqrt_bema",
        "extra_pools": ["a", "b_good_ml", "c_norm_ml"],
        "extra_frac": 0.80,
        "anneal_start": 0.55,
        "anneal_end": 0.82,
        "lr_shape": "1m_sqrt",
        "wsd_decay": 0.55,
        "min_lr_frac": 0.002,
        "cd_b2_max": 0.992,
        "cd_b2_start": 0.75,
        "sphere_bema": True,
        "ctx_ent": False,
        "twin_rotate": True,
        "zero_sys_after_step": 64,
        "anneal_min_override": -1.0,
        "anneal_min_dead": 0.25,
        "fball_final_scale": 1.0,
    },
]


def extra_mix_prob(t_frac: float, extra_frac: float, anneal_start: float, anneal_end: float) -> float:
    """Probability of drawing the current training batch from /data/train/extra/ at clock fraction t_frac."""
    if extra_frac <= 0.0:
        return 0.0
    if t_frac < anneal_start:
        return float(extra_frac)
    if t_frac >= anneal_end:
        return 0.0
    if anneal_end <= anneal_start + 1e-9:
        return 0.0
    return float(extra_frac) * (anneal_end - t_frac) / (anneal_end - anneal_start)


def fball_lr_integral_scale(
    t_frac: float,
    lr_shape: str,
    wsd_decay: float,
    min_lr_frac: float,
    final_scale: float,
) -> float:
    """Exact closed-form WSD LR-integral Frobenius-ball radius schedule `S(t) = final_scale ** (F(t) / F(1))`.

    100% invariant to step count and GPU throughput; freezes smoothly during cooldown/SWA.
    """
    fs = float(final_scale)
    if fs >= 0.999999 or fs <= 0.0:
        return 1.0
    p = max(0.0, min(1.0, float(t_frac)))
    d = max(0.0, min(0.999, float(wsd_decay)))
    r = max(0.0, min(1.0, float(min_lr_frac)))
    cd = 1.0 - d
    if lr_shape == "1m_sqrt":
        F_tot = d + cd * ((1.0 / 3.0) + (2.0 / 3.0) * r)
        if p <= d:
            F_p = p
        else:
            u = min(1.0, (p - d) / max(1e-9, cd))
            F_p = d + cd * (r * u + (1.0 - r) * (u - (2.0 / 3.0) * (u ** 1.5)))
    else:
        F_tot = d + cd * (0.5 + 0.5 * r)
        if p <= d:
            F_p = p
        else:
            u = min(1.0, (p - d) / max(1e-9, cd))
            F_p = d + cd * (r * u + (1.0 - r) * (u - 0.5 * u * u))
    frac = max(0.0, min(1.0, F_p / max(1e-9, F_tot)))
    return fs ** frac


def _select_stratified_subset(
    src_offs: np.ndarray,
    raw_meta,
    seed: int = 1337,
    target_src_toks: int = 40_000_000,
    n_val_sel: int = 64,
    n_val_indep: int = 160,
    smoke_mode: bool = False,
):
    """Repo-disjoint holdout (val_sel + disjoint val_indep) + whole-repo Zipf-stratified train subset.

    Whole-repo sampling preserves intact `instance_id` twin pairs, exact `/data/train` repo Zipf skew,
    and exact `resolved=1` balance.
    """
    N = len(src_offs)
    lens = (src_offs[:, 1] - src_offs[:, 0]).astype(np.int64)
    rng = np.random.default_rng((int(seed), 424242))

    if raw_meta is not None:
        res_full, repos_full, _ = raw_meta
        has_repos = sum(1 for r in repos_full if r) >= max(4, N // 4)
    else:
        res_full = np.ones(N, dtype=np.int8)
        repos_full = [""] * N
        has_repos = False

    by_repo = collections.defaultdict(list)
    for i in range(N):
        if lens[i] < 16:
            continue
        rkey = repos_full[i] if (has_repos and repos_full[i]) else f"__syn_repo_{i // 2}"
        by_repo[rkey].append(i)

    all_repos = sorted(by_repo.keys())
    rng.shuffle(all_repos)

    # 1. Pick strictly disjoint unseen-repo holdout sets: val_sel (for SWA/BEMA selection) & val_indep (zero bias)
    max_per_repo = 2 if smoke_mode else 3
    val_sel_src, val_indep_src = [], []
    holdout_repos = set()

    # Prefer medium/small repos (<=16 docs) for holdout so giant repos don't skew holdout
    small_repos = [r for r in all_repos if len(by_repo[r]) <= 16]
    other_repos = [r for r in all_repos if len(by_repo[r]) > 16]
    cand_hold_repos = small_repos + other_repos

    for r in cand_hold_repos:
        if len(val_sel_src) >= n_val_sel and len(val_indep_src) >= n_val_indep:
            break
        docs = by_repo[r]
        res1_docs = [d for d in docs if (not has_repos) or int(res_full[d]) == 1]
        if not res1_docs:
            continue
        rng.shuffle(res1_docs)
        take = res1_docs[:max_per_repo]
        if len(val_indep_src) < n_val_indep:
            need = min(len(take), n_val_indep - len(val_indep_src))
            val_indep_src.extend(take[:need])
            holdout_repos.add(r)
        elif len(val_sel_src) < n_val_sel:
            need = min(len(take), n_val_sel - len(val_sel_src))
            val_sel_src.extend(take[:need])
            holdout_repos.add(r)

    # 2. Sample whole training repos stratified across repo-size buckets to preserve real Zipf skew & twins
    train_repos = [r for r in all_repos if r not in holdout_repos]
    if smoke_mode:
        train_src = []
        tot = 0
        for r in train_repos:
            for d in by_repo[r]:
                train_src.append(d)
                tot += int(lens[d])
            if tot >= target_src_toks and len(train_src) >= 16:
                break
        if not train_src:
            train_src = [i for i in range(N) if i not in set(val_sel_src) and i not in set(val_indep_src)]
    else:
        buckets = [[], [], [], []]  # [1..4], [5..20], [21..80], [81+]
        for r in train_repos:
            c = len(by_repo[r])
            if c <= 4:
                buckets[0].append(r)
            elif c <= 20:
                buckets[1].append(r)
            elif c <= 80:
                buckets[2].append(r)
            else:
                buckets[3].append(r)
        for b in buckets:
            rng.shuffle(b)
        b_toks = [sum(int(lens[d]) for r in b for d in by_repo[r]) for b in buckets]
        tot_pool_toks = max(1, sum(b_toks))
        train_src = []
        train_repos_used = []
        for b, bt in zip(buckets, b_toks):
            quota = target_src_toks * (bt / float(tot_pool_toks))
            acc = 0
            for r in b:
                r_docs = by_repo[r]
                r_toks = sum(int(lens[d]) for d in r_docs)
                if acc > 0 and acc + r_toks > quota * 1.35 and len(train_src) >= 64:
                    continue
                train_src.extend(r_docs)
                train_repos_used.append(r)
                acc += r_toks
                if acc >= quota:
                    break

    train_src = sorted(set(int(x) for x in train_src))
    val_sel_src = sorted(set(int(x) for x in val_sel_src))
    val_indep_src = sorted(set(int(x) for x in val_indep_src))
    selected_src = train_src + val_sel_src + val_indep_src
    src_to_loc = {s: idx for idx, s in enumerate(selected_src)}

    train_loc = [src_to_loc[s] for s in train_src]
    val_sel_loc = [src_to_loc[s] for s in val_sel_src]
    val_indep_loc = [src_to_loc[s] for s in val_indep_src]

    stats = {
        "n_train_docs": len(train_src),
        "n_val_sel_docs": len(val_sel_src),
        "n_val_indep_docs": len(val_indep_src),
        "train_src_toks_m": round(sum(int(lens[d]) for d in train_src) / 1e6, 2),
        "n_holdout_repos": len(holdout_repos),
    }
    return selected_src, train_loc, val_sel_loc, val_indep_loc, set(val_sel_src) | set(val_indep_src), stats


@torch.no_grad()
def eval_docs_decomposed(
    model,
    toks_np: np.ndarray,
    cats_np: np.ndarray,
    offs: np.ndarray,
    doc_ids,
    pb_lens: np.ndarray,
    T_win: int,
    eos_id: int,
    eot_id: int,
    rope_cos: torch.Tensor,
    rope_sin: torch.Tensor,
    device: torch.device,
    max_windows: int = 2,
):
    """Exact tool_args BPB decomposed into total (6|7), args_synth (6), args_copy (7) + per-doc arrays.

    Projects ONLY the ~10% `<tool_args>` positions through `lm_head` -> 3x faster & bit-exact FP32 log_softmax!
    """
    was_train = model.training
    model.eval()
    ln2 = math.log(2.0)
    stride = max(1, int(T_win) // 2)
    n_d = len(doc_ids)
    d_nll_tot = np.zeros(n_d, dtype=np.float64)
    d_byt_tot = np.zeros(n_d, dtype=np.int64)
    d_nll_syn = np.zeros(n_d, dtype=np.float64)
    d_byt_syn = np.zeros(n_d, dtype=np.int64)
    d_nll_cpy = np.zeros(n_d, dtype=np.float64)
    d_byt_cpy = np.zeros(n_d, dtype=np.int64)

    W_head = model.lm_head.weight.detach().float()
    use_amp = (device.type == "cuda")

    for i, d_idx in enumerate(doc_ids):
        lo, hi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
        n_w = 0
        for w_lo, w_hi, sc_start in PS._iter_doc_windows(lo, hi, T_win, stride):
            if n_w >= max_windows:
                break
            ids_np = np.asarray(toks_np[w_lo:w_hi], dtype=np.int64)
            cats_w = np.asarray(cats_np[w_lo:w_hi], dtype=np.uint8)
            Tw = int(len(ids_np))
            if Tw < 2:
                continue
            tgt_cats = cats_w[1:Tw]
            m_tot = (tgt_cats == 6) | (tgt_cats == 7)
            if sc_start > 0:
                m_tot[: max(0, sc_start - 1)] = False
            if not bool(m_tot.any()):
                n_w += 1
                continue

            ids_1d = torch.from_numpy(ids_np).to(device)
            cu, _, pos, dk = M.doc_boundaries_and_pos(ids_1d.unsqueeze(0), eos_id=eos_id)
            cos = rope_cos.index_select(0, pos)
            sin = rope_sin.index_select(0, pos)
            log_pos = torch.log1p(pos.to(torch.float32) * (1.0 / 16.0))
            sink_loc = (~dk) | (ids_1d == eot_id) if eot_id >= 0 else (~dk)

            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.hidden(ids_1d, cos, sin, dk, cu, Tw, log_pos=log_pos, sink_local=sink_loc)
            else:
                h = model.hidden(ids_1d, cos, sin, dk, cu, Tw, log_pos=log_pos, sink_local=sink_loc)

            pos_sel_np = np.flatnonzero(m_tot)
            pos_sel = torch.from_numpy(pos_sel_np).to(device=device, dtype=torch.long)
            h_sel = h.index_select(0, pos_sel).float()
            logits_sel = F.linear(h_sel, W_head)
            tgt_sel = ids_1d[pos_sel + 1]
            nll_sel = F.cross_entropy(logits_sel, tgt_sel, reduction="none").detach().cpu().numpy().astype(np.float64)

            tgt_np = ids_np[pos_sel_np + 1]
            byt_sel = pb_lens[tgt_np].astype(np.int64)
            cat_sel = tgt_cats[pos_sel_np]
            is_syn = (cat_sel == 6)
            is_cpy = (cat_sel == 7)

            d_nll_tot[i] += float(nll_sel.sum())
            d_byt_tot[i] += int(byt_sel.sum())
            if bool(is_syn.any()):
                d_nll_syn[i] += float(nll_sel[is_syn].sum())
                d_byt_syn[i] += int(byt_sel[is_syn].sum())
            if bool(is_cpy.any()):
                d_nll_cpy[i] += float(nll_sel[is_cpy].sum())
                d_byt_cpy[i] += int(byt_sel[is_cpy].sum())
            n_w += 1

    if was_train:
        model.train()

    def _bpb(nll_a, byt_a):
        tb = int(byt_a.sum())
        return float(nll_a.sum() / (ln2 * tb)) if tb > 0 else 99.0

    return {
        "bpb_total": _bpb(d_nll_tot, d_byt_tot),
        "bpb_synth": _bpb(d_nll_syn, d_byt_syn),
        "bpb_copy": _bpb(d_nll_cpy, d_byt_cpy),
        "bytes_total": int(d_byt_tot.sum()),
        "bytes_synth": int(d_byt_syn.sum()),
        "bytes_copy": int(d_byt_cpy.sum()),
        "doc_bits_total": (d_nll_tot / ln2).tolist(),
        "doc_bytes_total": d_byt_tot.tolist(),
        "doc_bits_synth": (d_nll_syn / ln2).tolist(),
        "doc_bytes_synth": d_byt_syn.tolist(),
        "doc_bits_copy": (d_nll_cpy / ln2).tolist(),
        "doc_bytes_copy": d_byt_cpy.tolist(),
    }


def paired_bootstrap_delta(res_arm: dict, res_ctrl: dict, key: str = "total", n_boot: int = 1000, seed: int = 777):
    """Paired document-level bootstrap mean delta (arm - ctrl) and SE across identical val_indep docs."""
    b_a = np.asarray(res_arm[f"doc_bits_{key}"], dtype=np.float64)
    y_a = np.asarray(res_arm[f"doc_bytes_{key}"], dtype=np.float64)
    b_c = np.asarray(res_ctrl[f"doc_bits_{key}"], dtype=np.float64)
    y_c = np.asarray(res_ctrl[f"doc_bytes_{key}"], dtype=np.float64)
    valid = (y_a > 0) & (y_c > 0)
    if int(valid.sum()) < 2:
        return 0.0, 0.0
    b_a, y_a, b_c, y_c = b_a[valid], y_a[valid], b_c[valid], y_c[valid]
    point = float(b_a.sum() / y_a.sum() - b_c.sum() / y_c.sum())
    rng = np.random.default_rng(seed)
    n = len(b_a)
    idx = rng.integers(0, n, size=(n_boot, n))
    da = b_a[idx].sum(axis=1) / np.maximum(y_a[idx].sum(axis=1), 1.0)
    dc = b_c[idx].sum(axis=1) / np.maximum(y_c[idx].sum(axis=1), 1.0)
    se = float(np.std(da - dc, ddof=1))
    return point, se


def _run_single_arm(arm_spec: dict, shared_dir: str, args, device: torch.device, smoke_mode: bool):
    """Runs one independent single-GPU (world=1) arm on the shared stratified multi-epoch corpus."""
    import train as TR

    t_arm0 = time.perf_counter()
    arm_id = int(arm_spec["arm_id"])
    arm_name = str(arm_spec["name"])
    seed = int(args.screen_seed)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    with open(os.path.join(shared_dir, "shared_meta.pkl"), "rb") as f:
        smeta = pickle.load(f)

    ctok = M.CopyTikTok.load(os.path.join(shared_dir, "custom_tok.json"))
    offs = np.load(os.path.join(shared_dir, "offsets.npy"))
    toks = np.memmap(os.path.join(shared_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    cats_mmap = np.memmap(os.path.join(shared_dir, "cats.bin"), dtype=np.uint8, mode="r")
    pb_lens = np.asarray(ctok.pb_lens, dtype=np.int64)
    _eot = ctok.token_to_id("<|eot_id|>")
    eot_id = int(_eot) if _eot is not None else -1

    sess_hashes = smeta["sess_hashes"]
    shard_of = smeta["shard_of"]
    eff_shards = smeta["eff_shards"]
    p_inc = smeta["p_inc"]
    repo_ids = smeta["repo_ids"]
    val_sel_docs = smeta["val_sel_docs"]
    val_indep_docs = smeta["val_indep_docs"]
    train_probe_docs = smeta["train_probe_docs"]
    twin_pkg_full = smeta["twin_pkg"]
    w_tc_shell = float(smeta["w_tc_shell"])
    w_reply = float(smeta["w_reply"])
    base_anneal_min = float(smeta["anneal_min"])
    H_big_np = smeta["H_big"]
    H_tri_np = smeta["H_tri"]
    n_tri_np = smeta["n_tri"]

    # Architecture: clean zero-pad 12L x 768D x 1536M (~135M) on GPU, tiny 4L x 128D in CPU smoke
    if smoke_mode:
        m_layers, m_hidden, m_mlp_dim, m_heads, m_kv_heads, m_head_dim = 4, 128, 256, 4, 4, 32
        m_win_sched = [64, 128, 64, -1]
        stages = [(256, 2, 0.45), (512, 1, 1.0)]
        T_final = 512
        max_windows_eval = 4
        arm_train_wall = 90.0
        target_steps = int(args.max_steps) if args.max_steps > 0 else 10
        n_bema_snaps = 4
        swa_k = 4
        milestone_passes = [0.5, 1.0]
        ms_val_docs = val_indep_docs
        ms_trn_docs = train_probe_docs
    else:
        m_layers, m_hidden, m_mlp_dim, m_heads, m_kv_heads, m_head_dim = 12, 768, 1536, 12, 12, 64
        m_win_sched = [1024, 2048, 4096, 8192, -1, 1024, 2048, 4096, 8192, -1, 4096, -1]
        stages = [(16384, 4, 0.28), (32768, 2, 1.00)]  # constant 65,536 tok/step across stages!
        T_final = 32768
        max_windows_eval = 2
        arm_train_wall = float(args.screen_arm_wall)
        n_bema_snaps = 24
        swa_k = 8
        milestone_passes = [1.0, 2.0, 3.0, 4.0, 5.0]
        ms_val_docs = val_indep_docs[:48]
        ms_trn_docs = train_probe_docs[:48]

    m_layer_windows = list(m_win_sched)
    twin_pkg = twin_pkg_full if arm_spec["twin_rotate"] else None
    holdout_set = smeta["holdout_set"]
    resampler = TR.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed + 555, twin_pkg=twin_pkg)
    cw_eff = 0 if smoke_mode else int(args.ctx_warmup)

    def pack_fn(T_stage: int, ep: int):
        return TR.pack_epoch_sharded_bins(
            offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=cw_eff,
            epoch=ep,
            layer_windows=m_layer_windows,
        )

    epoch_cache = {}
    for (T_s, _, _) in stages:
        if (T_s, 0) not in epoch_cache:
            epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

    # Exact sampler-epoch token count at T_final so pass milestones are exact & identical across arms!
    bins_ep0 = epoch_cache[(T_final, 0)][0]
    toks_per_pass = max(1, len(bins_ep0) * T_final)
    toks_per_step = stages[-1][0] * stages[-1][1]
    steps_per_pass = max(1.0, toks_per_pass / float(toks_per_step))
    if not smoke_mode:
        target_steps = max(40, int(round(float(args.screen_target_passes) * steps_per_pass)))

    holo_gammas = [float(x) for x in args.holo_gammas.split(",") if x.strip()]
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
        rope_dim=min(int(args.rope_dim), m_head_dim // 2),
        seq_len=T_final,
        short_window=args.short_window,
        window_pattern=args.window_pattern,
        window_schedule=m_win_sched,
        rope_theta=args.rope_theta,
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
        emb_drop=float(args.emb_drop),
    )

    model = M.MHGAU(mcfg).to(device)
    model.reset_parameters(seed)
    opt = OZ.ShardedSplitMuonH(
        model, rank=0, world=1,
        horizon_b2=bool(args.horizon_b2),
        mom_warm_steps=100 if not smoke_mode else 4,
        emb_wd=float(args.emb_wd),
    )
    if args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()
    rope_cos, rope_sin = M.rope_tables(T_final, mcfg["rope_dim"], args.rope_theta, device)

    max_local_toks = max(T_s * B_s for (T_s, B_s, _) in stages)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=max_local_toks, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=True
    )
    args_stats_out = torch.zeros(2, dtype=torch.float32, device=device)

    use_mtp = (args.mtp2_weight > 0.0 or args.mtp3_weight > 0.0) and int(args.mtp_cap) > 0
    mtp_cap = min(int(args.mtp_cap), max_local_toks)
    if use_mtp:
        mtp_mod = TR.ToolCallMTPAdapter(m_hidden, eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(seed)
        mtp_params = list(mtp_mod.parameters())
        mtp_flat_numel = sum(p.numel() for p in mtp_params)
        mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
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
                fused=torch.cuda.is_available(),
            )

        mtp_opt = _make_mtp_opt()
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap, vocab=ctok.vocab_size, hidden=m_hidden, device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap, dtype=torch.float32, device=device)
    else:
        mtp_mod = mtp_opt = mtp_ws = mtp_zero_amask = mtp_flat_buf = mtp_flat_views = None

    # Shared 9-Category LUTs (`0:tool_dead, 1:sys, 2:user, 3:think_dead, 4:reply, 5:tc_shell, 6:args_synth, 7:args_copy, 8:copy_src`)
    w_dead_lut = torch.tensor(
        [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32, device=device,
    )
    w_ctx_lut = torch.tensor(
        [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0],
        dtype=torch.float32, device=device,
    )
    w_ctx_nosys_lut = torch.tensor(
        [0.0, 0.0, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0],
        dtype=torch.float32, device=device,
    )
    w_src_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src],
        dtype=torch.float32, device=device,
    )
    w_synth_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        dtype=torch.float32, device=device,
    )
    w_copy_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        dtype=torch.float32, device=device,
    )
    mtp_cat_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0],
        dtype=torch.float32, device=device,
    )
    conj_cat_lut = torch.tensor(
        [True, False, True, True, False, False, True, True, True],
        dtype=torch.bool, device=device,
    )
    tagger_loc = TR.ToolArgsTokenTagger(ctok)
    phi_lut_gpu = torch.from_numpy(tagger_loc.phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = (int(np.sum(tagger_loc.phi_arr >= 0)) > 0) and (float(args.beta_conj_max) > 0.0)

    H_big_gpu = torch.from_numpy(H_big_np).to(device) if arm_spec["ctx_ent"] else None
    H_tri_gpu = torch.from_numpy(H_tri_np).to(device) if arm_spec["ctx_ent"] else None
    n_tri_gpu = torch.from_numpy(n_tri_np).to(device) if arm_spec["ctx_ent"] else None

    anneal_min_eff = float(arm_spec["anneal_min_override"]) if arm_spec["anneal_min_override"] >= 0.0 else base_anneal_min
    anneal_min_dead = float(arm_spec["anneal_min_dead"])
    anneal_min_src = 1.0 if anneal_min_eff >= 0.999 else 0.50
    lr_shape = str(arm_spec["lr_shape"])
    wsd_decay = float(arm_spec["wsd_decay"])
    min_lr_frac = float(arm_spec["min_lr_frac"])
    cd_b2_max = float(arm_spec["cd_b2_max"])
    cd_b2_start = float(arm_spec["cd_b2_start"])
    zero_sys_after = int(arm_spec["zero_sys_after_step"])

    peak_lr = 0.012 * float(args.lr_mult)
    peak_adam_lr = 0.004 * float(args.lr_mult)
    peak_mtp_lr = 0.0012 * float(args.lr_mult)
    use_direct_leaf = (device.type == "cuda") or (M.TK._TRITON_CPU and M.TK._HAS_TRITON)
    head_works = []

    def compute_aux_schedules(t_frac: float, af_cur: float):
        if t_frac <= 0.68:
            af_dead = 1.0
        else:
            p = min(1.0, (t_frac - 0.68) / 0.32)
            af_dead = anneal_min_dead + 0.5 * (1.0 - anneal_min_dead) * (1.0 + math.cos(math.pi * p))
        af_src = max(anneal_min_src, af_cur)
        if t_frac <= 0.72:
            w6_cur, w7_cur = float(args.w_args_synth), float(args.w_args_copy)
        else:
            p = min(1.0, (t_frac - 0.72) / 0.28)
            g = 0.5 * (1.0 + math.cos(math.pi * p))
            w6_cur = 1.0 + (float(args.w_args_synth) - 1.0) * g
            w7_cur = 1.0 + (float(args.w_args_copy) - 1.0) * g
        if t_frac >= args.stage2_end:
            stg12 = 0.0
        elif t_frac <= args.stage1_end:
            stg12 = 1.0
        else:
            stg12 = 1.0 - (t_frac - args.stage1_end) / max(1e-6, args.stage2_end - args.stage1_end)
        beta_conj = (float(args.beta_conj_max) * stg12) if has_conj_vocab else 0.0
        lam2 = (float(args.mtp2_weight) * stg12) if use_mtp else 0.0
        lam3 = (float(args.mtp3_weight) * stg12) if use_mtp else 0.0
        return af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3

    def run_step(batch_tuple, lr_cur: float, adam_lr_cur: float, af_cur: float, mom_cd_cur: float, t_frac_cur: float, step_cur: int, b2_override: float, fball_rad_mult: float = 1.0):
        ids, cu, mx, pos_ids, doc_keep, tgt, cat_tgt, valid = batch_tuple
        vf = valid.to(torch.float32)
        cat_idx = cat_tgt.long()
        af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3 = compute_aux_schedules(t_frac_cur, af_cur)

        use_nosys = (zero_sys_after > 0) and (step_cur > zero_sys_after)
        w_lut_cur = (
            af_dead * w_dead_lut
            + af_cur * (w_ctx_nosys_lut if use_nosys else w_ctx_lut)
            + af_src * w_src_lut
            + w6_cur * w_synth_lut
            + w7_cur * w_copy_lut
        )
        w_tot = w_lut_cur.index_select(0, cat_idx) * vf
        a_mask = ((cat_tgt == 6) | (cat_tgt == 7)).to(torch.float32) * vf

        if H_big_gpu is not None:
            ent_a0 = float(args.ctx_ent_anneal_start)
            ent_str = 1.0 if t_frac_cur <= ent_a0 else max(0.0, 1.0 - (t_frac_cur - ent_a0) / max(1e-6, 1.0 - ent_a0))
            if ent_str > 1e-6:
                m_ent = GB.compute_prefix_entropy_mult(
                    ids, pos_ids, a_mask, H_big_gpu, H_tri_gpu, n_tri_gpu,
                    lo=float(args.ctx_ent_lo), hi=float(args.ctx_ent_hi),
                    ent_pow=float(args.ctx_ent_pow), strength=ent_str,
                )
                w_tot = w_tot * m_ent

        if beta_conj > 0.0:
            raw_phi = phi_lut_gpu.index_select(0, tgt)
            use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
            conj_tgt = torch.where(use_conj, raw_phi, -1)
        else:
            conj_tgt = None

        mtp_active = use_mtp and (lam2 > 0.0 or lam3 > 0.0)
        idx2 = idx3 = w2_sel = w3_sel = None
        w2_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_sum = torch.zeros((), dtype=torch.float32, device=device)
        if mtp_active:
            N_loc = valid.shape[0]
            if lam2 > 0.0 and N_loc >= 2:
                valid2 = valid[:-1] & valid[1:]
                w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                w2_sel, idx2 = torch.topk(w2_cand, k=min(mtp_cap, N_loc - 1), largest=True, sorted=False)
                w2_sum = w2_sel.sum()
            if lam3 > 0.0 and N_loc >= 3:
                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                w3_sel, idx3 = torch.topk(w3_cand, k=min(mtp_cap, N_loc - 2), largest=True, sorted=False)
                w3_sum = w3_sel.sum()

        w_stats = torch.stack([w_tot.sum(), w2_sum, w3_sum])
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
        if args.head_drop > 0.0 and model.training:
            h = F.dropout(h, p=float(args.head_drop), training=True)

        loss_main = CK.FusedDenseBF16CE.apply(
            h, opt.head_act, tgt, w_tot, a_mask,
            w_stats[0], None, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
            conj_tgt, beta_conj, True,
        )
        total_loss = loss_main
        if mtp_active:
            W_det = opt.head_act.detach()
            emb_det = model.embed.weight.detach()
            if lam2 > 0.0 and idx2 is not None and idx2.numel() > 0:
                m2 = idx2.numel()
                z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt.index_select(0, idx2)))
                loss2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                total_loss = total_loss + lam2 * loss2
            if lam3 > 0.0 and idx3 is not None and idx3.numel() > 0:
                m3 = idx3.numel()
                z3 = mtp_mod.head3(
                    h.index_select(0, idx3),
                    emb_det.index_select(0, tgt.index_select(0, idx3)),
                    emb_det.index_select(0, tgt.index_select(0, idx3 + 1)),
                )
                loss3 = CK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                    w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False,
                )
                total_loss = total_loss + lam3 * loss3

        total_loss.backward()

        if mtp_active:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv and p.grad is not None:
                    fv.copy_(p.grad)
                    p.grad = fv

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
            mom_cd_frac=mom_cd_cur, batch_mult=1.0, b2_override=b2_override,
            fball_rad_mult=fball_rad_mult,
        )
        if mtp_active and lr_cur > 0.0:
            mtp_norm = mtp_flat_buf.norm()
            mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
            mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
            for grp in mtp_opt.param_groups:
                grp["lr"] = mtp_lr
            mtp_opt.step()

        if not use_direct_leaf:
            opt.sync_fp32_to_model()
        return loss_main, st

    # Unclocked warmup across peak stage shapes (prevents OOM/allocator jitter; Item 7)
    init_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().clone() for k, v in mtp_mod.state_dict().items()} if use_mtp else None
    for s_i, (T_s, B_s, _) in enumerate(stages):
        if device.type != "cuda" and s_i > 0:
            break
        n_warm = 2 if (s_i == 0 and args.compile and device.type == "cuda") else 1
        w_ld = TR.StageLoader(
            toks, cats_mmap, T_s, B_s, 0, 1, seed + 1000,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
        )
        for _ in range(n_warm):
            b_w = w_ld.next(device)
            run_step(b_w, 0.0, 0.0, 1.0, 0.0, 0.05 if s_i == 0 else 0.80, 0, -1.0)
        w_ld.stop()
    model.load_state_dict(init_sd)
    del init_sd
    if use_mtp and init_mtp_sd is not None:
        mtp_mod.load_state_dict(init_mtp_sd)
        del init_mtp_sd
        mtp_opt = _make_mtp_opt()
        if mtp_flat_buf is not None:
            mtp_flat_buf.zero_()
    opt.reset_from_model()
    opt.zero_grads()

    # Setup SWA / Sphere-BEMA accumulators
    use_bema = bool(arm_spec["sphere_bema"])
    bema_acc = GB.SphereBEMAAccumulator(
        start_frac=0.76, med_frac=0.88, short_frac=0.94, anchor_frac=0.80, n_snaps=n_bema_snaps
    ) if use_bema else None
    swa_milestones = [0.78 + (0.990 - 0.78) * (i / max(1, swa_k - 1)) for i in range(swa_k)] if not use_bema else []
    swa_next_i = 0
    swa_acc = None
    swa_n = 0

    cur_s = 0
    cur_T, cur_B, cur_end = stages[0]
    loader = TR.StageLoader(
        toks, cats_mmap, cur_T, cur_B, 0, 1, seed,
        ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
    )

    # Optional /data/train/extra/ StageLoader for this arm (identical (T, B) & work-matched packing)
    extra_pools = list(arm_spec.get("extra_pools", []))
    extra_frac = float(arm_spec.get("extra_frac", 0.0))
    anneal_start = float(arm_spec.get("anneal_start", 1.01))
    anneal_end = float(arm_spec.get("anneal_end", 1.01))
    extra_loader = None
    extra_toks_arr = extra_cats_arr = extra_offs_arr = None
    extra_epoch_cache = None
    extra_pack_fn = None
    if extra_pools and extra_frac > 0.0:
        extra_toks_arr, extra_cats_arr, extra_offs_arr = EP.load_concat_pools(extra_pools, shared_dir)
        if len(extra_offs_arr) >= 2 and len(extra_toks_arr) > cur_T:
            n_ex = len(extra_offs_arr)
            ex_p_inc = np.ones(n_ex, dtype=np.float64)
            ex_repo_ids = np.arange(n_ex, dtype=np.int64)
            ex_shard_of = np.zeros(n_ex, dtype=np.int64)
            ex_hashes = (np.arange(n_ex, dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
            ex_resampler = TR.GoldenEpochResampler(ex_p_inc, ex_repo_ids, set(), seed + 999 + arm_id, twin_pkg=None)

            def _make_ex_pack(offs_e, shard_e, resamp_e, hash_e):
                def _pf(T_stage: int, ep: int):
                    return TR.pack_epoch_sharded_bins(
                        offs_e, T_stage, shard_e, 1, resamp_e, hash_e,
                        one_win_per_sess=bool(args.one_win_per_sess),
                        ctx_warmup=cw_eff,
                        epoch=ep,
                        layer_windows=m_layer_windows,
                    )
                return _pf

            extra_pack_fn = _make_ex_pack(extra_offs_arr, ex_shard_of, ex_resampler, ex_hashes)
            extra_epoch_cache = {}
            for (T_s, _, _) in stages:
                if (T_s, 0) not in extra_epoch_cache:
                    extra_epoch_cache[(T_s, 0)] = extra_pack_fn(T_s, 0)
            extra_loader = TR.StageLoader(
                extra_toks_arr, extra_cats_arr, cur_T, cur_B, 0, 1, seed + 777 + arm_id,
                ctok.bos_id, ctok.eos_id, args.work_match_block, extra_epoch_cache, extra_pack_fn,
            )

    t0 = time.perf_counter()
    t_eval_acc = 0.0
    step = 0
    stage_steps = 0
    extra_stage_steps = 0
    extra_steps = 0
    target_only_steps = 0
    extra_credit = 0.0
    total_toks = 0
    ms_next_i = 0
    milestones_log = []
    warmup_steps = 4 if smoke_mode else 30
    fball_final_scale = float(arm_spec.get("fball_final_scale", 1.0))
    fball_s_prev = 1.0

    ex_tok_m = (len(extra_toks_arr) / 1e6) if extra_toks_arr is not None else 0.0
    print(
        f"[arm {arm_id} {arm_name}] start L={m_layers} D={m_hidden} mlp={m_mlp_dim} "
        f"toks_per_pass={toks_per_pass/1e6:.2f}M steps_per_pass={steps_per_pass:.1f} "
        f"target_steps={target_steps} max_wall={arm_train_wall:.0f}s "
        f"extra={extra_pools} ex_tok={ex_tok_m:.1f}M ex_frac={extra_frac:.2f} "
        f"ex_ann=[{anneal_start:.2f}->{anneal_end:.2f}] lr_shape={lr_shape} "
        f"wsd={wsd_decay} min_lr={min_lr_frac} b2_max={cd_b2_max} bema={int(use_bema)} twin={int(arm_spec['twin_rotate'])}",
        flush=True,
    )

    try:
        while True:
            t_train = time.perf_counter() - t0 - t_eval_acc
            if step >= target_steps or t_train >= arm_train_wall:
                break
            t_frac = min(1.0, max(step / float(max(1, target_steps)), t_train / max(1.0, arm_train_wall)))

            # Stage switch (synchronized across both target and extra loaders)
            while cur_s + 1 < len(stages) and t_frac >= stages[cur_s][2]:
                ep_c, f_c = loader.cursor_state(stage_steps)
                loader.stop()
                ex_ep_c, ex_f_c = (0, 0.0)
                if extra_loader is not None:
                    ex_ep_c, ex_f_c = extra_loader.cursor_state(extra_stage_steps)
                    extra_loader.stop()
                cur_s += 1
                stage_steps = 0
                extra_stage_steps = 0
                cur_T, cur_B, cur_end = stages[cur_s]
                loader = TR.StageLoader(
                    toks, cats_mmap, cur_T, cur_B, 0, 1, seed + 37 * cur_s,
                    ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, pack_fn,
                    start_ep=ep_c, start_frac=f_c,
                )
                if extra_loader is not None:
                    extra_loader = TR.StageLoader(
                        extra_toks_arr, extra_cats_arr, cur_T, cur_B, 0, 1, seed + 777 + arm_id + 37 * cur_s,
                        ctok.bos_id, ctok.eos_id, args.work_match_block, extra_epoch_cache, extra_pack_fn,
                        start_ep=ex_ep_c, start_frac=ex_f_c,
                    )

            lr_f, af_cur, mom_cd_cur = TR.clock_wsd_schedule(
                t_frac, step, warmup_steps, wsd_decay, min_lr_frac,
                anneal_min_eff, bool(args.mom_cooldown), lr_shape=lr_shape,
            )
            b2_ov = -1.0
            if cd_b2_max > 0.0 and t_frac > cd_b2_start:
                p_b2 = min(1.0, (t_frac - cd_b2_start) / max(1e-6, 1.0 - cd_b2_start))
                b2_ov = 0.98 + (cd_b2_max - 0.98) * p_b2

            t_frac_fball = min(1.0, max((step + 1) / float(max(1, target_steps)), t_train / max(1.0, arm_train_wall)))
            fball_s_cur = min(
                fball_s_prev,
                fball_lr_integral_scale(t_frac_fball, lr_shape, wsd_decay, min_lr_frac, fball_final_scale),
            )
            fball_rad_mult = fball_s_cur / max(1e-8, fball_s_prev)
            fball_s_prev = fball_s_cur

            p_ex = extra_mix_prob(t_frac, extra_frac, anneal_start, anneal_end)
            use_ex_batch = False
            if extra_loader is not None and p_ex > 0.0:
                extra_credit += p_ex
                if extra_credit >= 1.0 - 1e-9:
                    extra_credit -= 1.0
                    use_ex_batch = True
            else:
                extra_credit = 0.0

            if use_ex_batch:
                batch = extra_loader.next(device)
                extra_steps += 1
                extra_stage_steps += 1
            else:
                batch = loader.next(device)
                target_only_steps += 1
                stage_steps += 1

            loss_main, _ = run_step(
                batch, peak_lr * lr_f, peak_adam_lr * lr_f, af_cur, mom_cd_cur, t_frac, step + 1, b2_ov,
                fball_rad_mult=fball_rad_mult,
            )
            step += 1
            total_toks += cur_T * cur_B
            passes_now = total_toks / float(toks_per_pass)

            # Collect SWA / Sphere-BEMA snapshots
            t_train_after = time.perf_counter() - t0 - t_eval_acc
            t_frac_after = min(1.0, max(step / float(max(1, target_steps)), t_train_after / max(1.0, arm_train_wall)))
            if use_bema and bema_acc.should_capture(t_frac_after):
                if use_direct_leaf:
                    opt.sync_fp32_to_model()
                bema_acc.add_snapshot_rank0(model.state_dict(), t_frac_after)
                bema_acc.advance(t_frac_after)
            elif (not use_bema) and swa_next_i < len(swa_milestones) and t_frac_after >= swa_milestones[swa_next_i]:
                if use_direct_leaf:
                    opt.sync_fp32_to_model()
                sd_cpu = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}
                if swa_acc is None:
                    swa_acc = sd_cpu
                else:
                    for k, v in sd_cpu.items():
                        swa_acc[k].add_(v)
                swa_n += 1
                while swa_next_i < len(swa_milestones) and t_frac_after >= swa_milestones[swa_next_i]:
                    swa_next_i += 1

            # Equal-pass milestone evaluation (excluded from training wall clock!)
            if ms_next_i < len(milestone_passes) and passes_now >= milestone_passes[ms_next_i]:
                te0 = time.perf_counter()
                if use_direct_leaf:
                    opt.sync_fp32_to_model()
                r_val = eval_docs_decomposed(
                    model, toks, cats_mmap, offs, ms_val_docs, pb_lens,
                    T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
                )
                r_trn = eval_docs_decomposed(
                    model, toks, cats_mmap, offs, ms_trn_docs, pb_lens,
                    T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
                )
                dt_e = time.perf_counter() - te0
                t_eval_acc += dt_e
                rec = {
                    "pass_target": float(milestone_passes[ms_next_i]),
                    "passes": round(passes_now, 3),
                    "step": int(step),
                    "tokens_m": round(total_toks / 1e6, 2),
                    "train_s": round(t_train_after, 1),
                    "val_tot": round(r_val["bpb_total"], 5),
                    "val_syn": round(r_val["bpb_synth"], 5),
                    "val_cpy": round(r_val["bpb_copy"], 5),
                    "trn_tot": round(r_trn["bpb_total"], 5),
                    "gap": round(r_val["bpb_total"] - r_trn["bpb_total"], 5),
                }
                milestones_log.append(rec)
                print(
                    f"[arm {arm_id} pass={rec['pass_target']:.1f}x step={step}] "
                    f"val={rec['val_tot']:.5f}(syn={rec['val_syn']:.5f},cpy={rec['val_cpy']:.5f}) "
                    f"trn={rec['trn_tot']:.5f} gap={rec['gap']:+.5f} train_s={rec['train_s']:.1f}s",
                    flush=True,
                )
                while ms_next_i < len(milestone_passes) and passes_now >= milestone_passes[ms_next_i]:
                    ms_next_i += 1
    finally:
        loader.stop()
        if extra_loader is not None:
            extra_loader.stop()

    t_train_final = time.perf_counter() - t0 - t_eval_acc
    if use_direct_leaf:
        opt.sync_fp32_to_model()

    # Post-loop full evaluation (final + SWA/BEMA)
    t_post0 = time.perf_counter()
    final_sd_cpu = {k: v.detach().float().cpu() for k, v in model.state_dict().items()}

    def _load_sd_fp32(sd_cpu: dict):
        cur_sd = model.state_dict()
        cast_sd = {k: sd_cpu[k].to(device=device, dtype=cur_sd[k].dtype) for k in cur_sd}
        model.load_state_dict(cast_sd)

    # Score FINAL on val_sel, full val_indep (160 docs), and full train_probe (80 docs)
    val_sel_final = eval_docs_decomposed(
        model, toks, cats_mmap, offs, val_sel_docs, pb_lens,
        T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
    )
    val_indep_final = eval_docs_decomposed(
        model, toks, cats_mmap, offs, val_indep_docs, pb_lens,
        T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
    )
    trn_final = eval_docs_decomposed(
        model, toks, cats_mmap, offs, train_probe_docs, pb_lens,
        T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
    )

    best_name = "final"
    best_sel_bpb = float(val_sel_final["bpb_total"])
    best_sd_cpu = final_sd_cpu
    cand_table = {
        "final": {
            "val_sel": round(val_sel_final["bpb_total"], 5),
            "val_indep": round(val_indep_final["bpb_total"], 5),
            "val_syn": round(val_indep_final["bpb_synth"], 5),
            "val_cpy": round(val_indep_final["bpb_copy"], 5),
        }
    }

    if use_bema and bema_acc.acc_wide is not None:
        means, ref_norms = bema_acc.finalize_means_rank0(final_sd_cpu)
        best_sph_name, best_sph_sel, best_sph_sd = None, 1e9, None
        for cname, is_sph, csd in bema_acc.iter_primary_candidates_rank0(means, final_sd_cpu, ref_norms):
            _load_sd_fp32(csd)
            rs = eval_docs_decomposed(
                model, toks, cats_mmap, offs, val_sel_docs, pb_lens,
                T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
            )
            ri = eval_docs_decomposed(
                model, toks, cats_mmap, offs, val_indep_docs, pb_lens,
                T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
            )
            cand_table[cname] = {
                "val_sel": round(rs["bpb_total"], 5),
                "val_indep": round(ri["bpb_total"], 5),
                "val_syn": round(ri["bpb_synth"], 5),
                "val_cpy": round(ri["bpb_copy"], 5),
            }
            if rs["bpb_total"] < best_sel_bpb:
                best_sel_bpb = float(rs["bpb_total"])
                best_name = cname
                best_sd_cpu = csd
            if is_sph and rs["bpb_total"] < best_sph_sel:
                best_sph_sel = float(rs["bpb_total"])
                best_sph_name = cname
                best_sph_sd = csd

        if best_sph_sd is not None:
            for cname, csd in bema_acc.iter_bema_candidates_rank0(best_sph_sd, final_sd_cpu, ref_norms):
                _load_sd_fp32(csd)
                rs = eval_docs_decomposed(
                    model, toks, cats_mmap, offs, val_sel_docs, pb_lens,
                    T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
                )
                ri = eval_docs_decomposed(
                    model, toks, cats_mmap, offs, val_indep_docs, pb_lens,
                    T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
                )
                cand_table[cname] = {
                    "val_sel": round(rs["bpb_total"], 5),
                    "val_indep": round(ri["bpb_total"], 5),
                    "val_syn": round(ri["bpb_synth"], 5),
                    "val_cpy": round(ri["bpb_copy"], 5),
                }
                if rs["bpb_total"] < best_sel_bpb:
                    best_sel_bpb = float(rs["bpb_total"])
                    best_name = cname
                    best_sd_cpu = csd
    elif (not use_bema) and swa_acc is not None and swa_n >= 1:
        tot_n = float(swa_n + 1)
        swa_mean = {k: (swa_acc[k] + final_sd_cpu[k]) / tot_n for k in final_sd_cpu}
        _load_sd_fp32(swa_mean)
        rs = eval_docs_decomposed(
            model, toks, cats_mmap, offs, val_sel_docs, pb_lens,
            T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
        )
        ri = eval_docs_decomposed(
            model, toks, cats_mmap, offs, val_indep_docs, pb_lens,
            T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
        )
        cand_table[f"euclid_swa_{swa_n+1}"] = {
            "val_sel": round(rs["bpb_total"], 5),
            "val_indep": round(ri["bpb_total"], 5),
            "val_syn": round(ri["bpb_synth"], 5),
            "val_cpy": round(ri["bpb_copy"], 5),
        }
        if rs["bpb_total"] < best_sel_bpb:
            best_sel_bpb = float(rs["bpb_total"])
            best_name = f"euclid_swa_{swa_n+1}"
            best_sd_cpu = swa_mean

    # Load selected winner strictly from val_sel, then evaluate full val_indep + train_probe
    _load_sd_fp32(best_sd_cpu)
    if best_name == "final":
        val_indep_post = val_indep_final
        trn_post = trn_final
    else:
        val_indep_post = eval_docs_decomposed(
            model, toks, cats_mmap, offs, val_indep_docs, pb_lens,
            T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
        )
        trn_post = eval_docs_decomposed(
            model, toks, cats_mmap, offs, train_probe_docs, pb_lens,
            T_final, ctok.eos_id, eot_id, rope_cos, rope_sin, device, max_windows=max_windows_eval,
        )

    # Save weights cleanly to shared_dir so Rank 0 can export the val_sel winner as model.pt
    arm_ckpt_path = os.path.join(shared_dir, f"arm_{arm_id}_model.pt")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, arm_ckpt_path)

    post_s = time.perf_counter() - t_post0
    res = {
        "arm_id": arm_id,
        "name": arm_name,
        "spec": arm_spec,
        "model_cfg": mcfg,
        "ckpt_path": arm_ckpt_path,
        "steps": int(step),
        "extra_steps": int(extra_steps),
        "target_steps": int(target_only_steps),
        "extra_frac_actual": round(extra_steps / float(max(1, step)), 3),
        "total_tokens": int(total_toks),
        "passes": round(total_toks / float(toks_per_pass), 3),
        "target_passes": round((target_only_steps * toks_per_step) / float(toks_per_pass), 3),
        "train_s": round(t_train_final, 2),
        "tok_per_s": round(total_toks / max(1e-3, t_train_final), 1),
        "post_s": round(post_s, 2),
        "arm_wall_s": round(time.perf_counter() - t_arm0, 2),
        "val_sel_final": round(val_sel_final["bpb_total"], 5),
        "val_sel_post": round(best_sel_bpb, 5),
        "best_cand": best_name,
        "final": {
            "val_tot": round(val_indep_final["bpb_total"], 5),
            "val_syn": round(val_indep_final["bpb_synth"], 5),
            "val_cpy": round(val_indep_final["bpb_copy"], 5),
            "trn_tot": round(trn_final["bpb_total"], 5),
            "gap": round(val_indep_final["bpb_total"] - trn_final["bpb_total"], 5),
        },
        "post": {
            "val_tot": round(val_indep_post["bpb_total"], 5),
            "val_syn": round(val_indep_post["bpb_synth"], 5),
            "val_cpy": round(val_indep_post["bpb_copy"], 5),
            "trn_tot": round(trn_post["bpb_total"], 5),
            "gap": round(val_indep_post["bpb_total"] - trn_post["bpb_total"], 5),
        },
        "milestones": milestones_log,
        "cand_table": cand_table,
        "val_indep_final_raw": val_indep_final,
        "val_indep_post_raw": val_indep_post,
    }

    print(
        f"[arm {arm_id} DONE {arm_name}] steps={step}(ex={extra_steps},tgt={target_only_steps}) "
        f"passes={res['passes']:.2f}x(tgt={res['target_passes']:.2f}x) "
        f"tok/s={res['tok_per_s']/1e3:.1f}k best={best_name} "
        f"FINAL(val={res['final']['val_tot']:.5f},trn={res['final']['trn_tot']:.5f},gap={res['final']['gap']:+.5f}) "
        f"POST(val={res['post']['val_tot']:.5f},syn={res['post']['val_syn']:.5f},cpy={res['post']['val_cpy']:.5f},"
        f"trn={res['post']['trn_tot']:.5f},gap={res['post']['gap']:+.5f}) wall={res['arm_wall_s']:.1f}s",
        flush=True,
    )
    return res


def run_screen15m(args):
    """Main entry point for the 8-arm parallel [B][15m] DataDecide screen."""
    import train as TR

    t_wall0 = time.perf_counter()
    use_ddp = "RANK" in os.environ
    if use_ddp:
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            local_rank = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=180))
        else:
            dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=180))
            device = torch.device("cpu")
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    smoke_mode = 0 < int(args.max_steps) <= 32
    shared_dir = None
    try:
        # Pick unique shared dir in /dev/shm (>= 6 GiB free) or /tmp fallback
        if rank == 0:
            base_shm = "/tmp"
            if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
                try:
                    if shutil.disk_usage("/dev/shm").free >= (6 << 30):
                        base_shm = "/dev/shm"
                except Exception:
                    base_shm = "/tmp"
            shared_dir = os.path.join(base_shm, f"sr42_extra15m_{os.getpid()}_{int(time.time())}")
            os.makedirs(shared_dir, exist_ok=True)
            os.makedirs(args.out, exist_ok=True)
        if use_ddp:
            obj = [shared_dir]
            dist.broadcast_object_list(obj, src=0)
            shared_dir = obj[0]

        train_dir = os.path.join(args.data, "train")
        extra_root = os.path.join(train_dir, "extra")
        tok_src_path = M.resolve_tokenizer_path(os.path.join(args.data, "tokenizer.json"), args.data)
        src_toks, src_offs = TR.load_source_tokens(train_dir)
        src_dec = TR.SourceDecoder(tok_src_path)

        # Phase A1: Rank-0 fast metadata + repo-stratified split + BPE fit (collective-safe try/except)
        t_setup0 = time.perf_counter()
        phase_a1_ok = True
        if rank == 0:
            try:
                meta_scanner = TR.AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=args.meta_timeout_s)
                raw_meta, meta_s, meta_err = meta_scanner.join()
                selected_src, train_loc, val_sel_loc, val_indep_loc, excl_src_set, sub_stats = _select_stratified_subset(
                    src_offs, raw_meta,
                    seed=int(args.screen_seed),
                    target_src_toks=140_000 if smoke_mode else int(args.screen_target_src_toks),
                    n_val_sel=4 if smoke_mode else 64,
                    n_val_indep=6 if smoke_mode else 160,
                    smoke_mode=smoke_mode,
                )
                ctok = TR.fit_copy_tokenizer(
                    src_toks, src_offs, src_dec,
                    target_vocab=args.target_vocab,
                    fit_docs=min(64, len(src_offs)) if smoke_mode else args.tok_fit_docs,
                    seed=int(args.screen_seed),
                    exclude_src_set=excl_src_set,
                    slice_toks=args.tok_fit_slice_toks,
                    max_mb=2.0 if smoke_mode else args.tok_fit_max_mb,
                    tc_frac=args.tok_fit_tc_frac,
                )
                ctok.save(os.path.join(shared_dir, "custom_tok.json"))
                ctok.save(os.path.join(args.out, "custom_tok.json"))
                val_repo_keys = set()
                if raw_meta is not None:
                    _, rep_f, _ = raw_meta
                    for li in list(val_sel_loc) + list(val_indep_loc):
                        rk = rep_f[int(selected_src[li])]
                        if rk:
                            val_repo_keys.add(rk)
                target_sys_block = ""
                for _si in range(min(8, len(src_offs))):
                    _slo, _shi = int(src_offs[_si, 0]), int(src_offs[_si, 1])
                    _head_txt, _, _ = src_dec.decode_body(src_toks, _slo, min(_shi, _slo + 4096))
                    _blk = EP.extract_sys_block(_head_txt)
                    if len(_blk) >= 512:
                        target_sys_block = _blk
                        break
                with open(os.path.join(shared_dir, "sel_src.pkl"), "wb") as f:
                    pickle.dump(
                        (selected_src, train_loc, val_sel_loc, val_indep_loc, raw_meta, sub_stats, meta_s, meta_err, val_repo_keys, target_sys_block),
                        f,
                    )
                print(
                    f"[extra15m setup] BPE+split done in {time.perf_counter()-t_setup0:.1f}s "
                    f"stats={sub_stats} val_repo_keys={len(val_repo_keys)} sys_b={len(target_sys_block)} shared_dir={shared_dir}",
                    flush=True,
                )
            except Exception:
                phase_a1_ok = False
                traceback.print_exc()
        if use_ddp:
            ok_obj = [phase_a1_ok]
            dist.broadcast_object_list(ok_obj, src=0)
            phase_a1_ok = bool(ok_obj[0])
        if not phase_a1_ok:
            raise RuntimeError("Phase A1 setup failed on rank 0")

        ctok = M.CopyTikTok.load(os.path.join(shared_dir, "custom_tok.json"))
        with open(os.path.join(shared_dir, "sel_src.pkl"), "rb") as f:
            selected_src, train_loc, val_sel_loc, val_indep_loc, raw_meta, sub_stats, meta_s, meta_err, val_repo_keys, target_sys_block = pickle.load(f)

        # Parallel retokenization + pre-tagging of ONLY the ~1,600 selected docs (< 4s!)
        tagger = TR.ToolArgsTokenTagger(ctok)
        n_sel = len(selected_src)
        my_idx = list(range(rank, n_sel, world))
        shard_toks, shard_cats, shard_lens = [], [], []
        bos_id, eos_id = ctok.bos_id, ctok.eos_id
        bs_enc = 64
        for i0 in range(0, len(my_idx), bs_enc):
            batch_li = my_idx[i0:i0 + bs_enc]
            texts, flags = [], []
            for li in batch_li:
                si = int(selected_src[li])
                s, hb, he = src_dec.decode_body(src_toks, int(src_offs[si, 0]), int(src_offs[si, 1]))
                texts.append(s)
                flags.append((hb, he))
            enc_list = ctok.encode_batch(texts, num_threads=max(1, min(4, (os.cpu_count() or 4) // max(1, world))))
            for li, ids, (hb, he) in zip(batch_li, enc_list, flags):
                n_i = len(ids) + int(hb) + int(he)
                arr = np.empty(n_i, dtype=np.uint32)
                pos = 0
                if hb:
                    arr[0] = bos_id
                    pos = 1
                if ids:
                    arr[pos:pos + len(ids)] = ids
                    pos += len(ids)
                if he:
                    arr[pos] = eos_id
                has_eos = (n_i > 0) and (int(arr[n_i - 1]) == eos_id)
                ids_no_eos = np.asarray(arr[:n_i - int(has_eos)], dtype=np.int64)
                cats = tagger.tag_session_slice(ids_no_eos, 0, n_i)
                shard_toks.append(arr)
                shard_cats.append(cats)
                shard_lens.append((li, n_i))
        sh_tok_cat = np.concatenate(shard_toks) if shard_toks else np.zeros(0, dtype=np.uint32)
        sh_cat_cat = np.concatenate(shard_cats) if shard_cats else np.zeros(0, dtype=np.uint8)
        sh_tok_cat.tofile(os.path.join(shared_dir, f"sh_tok_{rank}.bin"))
        sh_cat_cat.tofile(os.path.join(shared_dir, f"sh_cat_{rank}.bin"))
        with open(os.path.join(shared_dir, f"sh_len_{rank}.pkl"), "wb") as f:
            pickle.dump(shard_lens, f)

        # Phase A2: Parallel build of all 6 /data/train/extra/ pools across ranks (strictly excluding val_repo_keys)
        extra_pool_stats_local = []
        if os.path.isdir(extra_root):
            needed_pools = ["a", "ab_raw", "b_good_seq", "b_good_ml", "c_norm_seq", "c_norm_ml"]
            my_pools = [pn for i, pn in enumerate(needed_pools) if (i % world) == rank]
            n_thr = max(1, min(4, (os.cpu_count() or 4) // max(1, world)))
            for pn in my_pools:
                try:
                    t_tgt = 180_000 if smoke_mode else (55_000_000 if pn == "ab_raw" else 45_000_000)
                    st_p = EP.build_single_pool(
                        pn, extra_root, ctok, tagger, val_repo_keys,
                        target_tokens=t_tgt,
                        out_dir=shared_dir,
                        num_threads=n_thr,
                        max_wall_s=15.0 if smoke_mode else 45.0,
                        target_sys_block=target_sys_block,
                    )
                    extra_pool_stats_local.append(st_p)
                    print(f"[extra_pool r{rank}] {st_p}", flush=True)
                except Exception:
                    traceback.print_exc()

        if use_ddp:
            dist.barrier()

        phase_a2_ok = True
        if rank == 0:
            try:
                doc_tok_map = {}
                doc_cat_map = {}
                for r in range(world):
                    rt = np.fromfile(os.path.join(shared_dir, f"sh_tok_{r}.bin"), dtype=np.uint32)
                    rc = np.fromfile(os.path.join(shared_dir, f"sh_cat_{r}.bin"), dtype=np.uint8)
                    with open(os.path.join(shared_dir, f"sh_len_{r}.pkl"), "rb") as f:
                        rl = pickle.load(f)
                    cur = 0
                    for li, ln in rl:
                        doc_tok_map[li] = rt[cur:cur + ln]
                        doc_cat_map[li] = rc[cur:cur + ln]
                        cur += ln
                    os.remove(os.path.join(shared_dir, f"sh_tok_{r}.bin"))
                    os.remove(os.path.join(shared_dir, f"sh_cat_{r}.bin"))
                    os.remove(os.path.join(shared_dir, f"sh_len_{r}.pkl"))

                offs = np.zeros((n_sel, 2), dtype=np.int64)
                ordered_t, ordered_c = [], []
                cur = 0
                for li in range(n_sel):
                    t_a = doc_tok_map[li]
                    c_a = doc_cat_map[li]
                    offs[li, 0] = cur
                    offs[li, 1] = cur + len(t_a)
                    cur += len(t_a)
                    ordered_t.append(t_a)
                    ordered_c.append(c_a)
                all_toks = np.concatenate(ordered_t)
                all_cats = np.concatenate(ordered_c)
                all_toks.tofile(os.path.join(shared_dir, "tokens.bin"))
                all_cats.tofile(os.path.join(shared_dir, "cats.bin"))
                np.save(os.path.join(shared_dir, "offsets.npy"), offs)

                if raw_meta is not None:
                    res_f, rep_f, ins_f = raw_meta
                    idx_np = np.asarray(selected_src, dtype=np.int64)
                    meta_loc = (res_f[idx_np], [rep_f[int(i)] for i in idx_np], [ins_f[int(i)] for i in idx_np])
                else:
                    meta_loc = None

                T_probe = 512 if smoke_mode else 32768
                _, w_tc_shell, w_reply, base_anneal_min = TR.probe_corpus_adaptation(all_cats, offs, args)
                prompt_hashes, sess_hashes, shard_of, _, eff_shards = TR.compute_prompt_hashes_and_shards(
                    all_toks, offs, tagger, args.stratify_shards, int(args.screen_seed) + 1000
                )
                holdout_set = set(val_sel_loc) | set(val_indep_loc)
                p_inc, repo_ids, sel_stats = TR.compute_selection_plan(
                    offs, meta_loc, prompt_hashes, holdout_set,
                    T=T_probe,
                    one_win_per_sess=bool(args.one_win_per_sess),
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                twin_pkg = GB.extract_equal_quality_twins(offs, meta_loc, prompt_hashes, holdout_set)

                # Filter val_sel / val_indep to docs with actual <tool_args> tokens
                val_sel_f = PS._filter_docs_with_args(val_sel_loc, all_cats, offs, T_probe, max(1, T_probe // 2), max_windows=4 if smoke_mode else 2)
                val_indep_f = PS._filter_docs_with_args(val_indep_loc, all_cats, offs, T_probe, max(1, T_probe // 2), max_windows=4 if smoke_mode else 2)
                if not val_sel_f:
                    val_sel_f = list(val_sel_loc)
                if not val_indep_f:
                    val_indep_f = list(val_indep_loc)
                train_probe_docs = GB.build_matched_train_probe_docs(
                    offs, all_cats, train_loc, val_indep_f[: (4 if smoke_mode else 80)],
                    meta_loc, p_inc, T=T_probe, max_windows=4 if smoke_mode else 2, seed=int(args.screen_seed),
                )

                # Fit causal 3-gram prefix entropy LUT only if any arm enables ctx_ent
                if any(bool(sp.get("ctx_ent", False)) for sp in ARM_SPECS):
                    H_big, H_tri, n_tri, ent_stats = GB.fit_causal_prefix_entropy_lut(
                        all_toks, offs, train_loc, ctok.vocab_size, seed=int(args.screen_seed),
                        fit_docs=len(train_loc), max_toks_per_doc=25000, tri_bits=20,
                    )
                else:
                    H_big, H_tri, n_tri, ent_stats = None, None, None, {"fit_s": 0.0}

                smeta = {
                    "sess_hashes": sess_hashes,
                    "shard_of": shard_of,
                    "eff_shards": eff_shards,
                    "p_inc": p_inc,
                    "repo_ids": repo_ids,
                    "holdout_set": holdout_set,
                    "val_sel_docs": val_sel_f,
                    "val_indep_docs": val_indep_f,
                    "train_probe_docs": train_probe_docs,
                    "twin_pkg": twin_pkg,
                    "w_tc_shell": w_tc_shell,
                    "w_reply": w_reply,
                    "anneal_min": base_anneal_min,
                    "H_big": H_big,
                    "H_tri": H_tri,
                    "n_tri": n_tri,
                    "ent_stats": ent_stats,
                    "sel_stats": sel_stats,
                    "sub_stats": sub_stats,
                }
                with open(os.path.join(shared_dir, "shared_meta.pkl"), "wb") as f:
                    pickle.dump(smeta, f)
                print(
                    f"[extra15m ready] setup_s={time.perf_counter()-t_setup0:.1f}s "
                    f"tot_ctok={len(all_toks)/1e6:.2f}M val_sel={len(val_sel_f)} val_indep={len(val_indep_f)} "
                    f"train_probe={len(train_probe_docs)} twins={len(twin_pkg[0])}",
                    flush=True,
                )
            except Exception:
                phase_a2_ok = False
                traceback.print_exc()

        if use_ddp:
            ok2 = [phase_a2_ok]
            dist.broadcast_object_list(ok2, src=0)
            phase_a2_ok = bool(ok2[0])
            dist.barrier()
            # Destroy process group BEFORE independent 1-GPU arms -> ZERO NCCL timeout risk!
            dist.destroy_process_group()
        if not phase_a2_ok:
            raise RuntimeError("Phase A2 setup failed on rank 0")

        # Select which arm this rank runs (supports world=8 or subset like --screen_arm_ids 0,7 in smoke)
        if args.screen_arm_ids:
            arm_ids = [int(x) for x in args.screen_arm_ids.split(",") if x.strip()]
        else:
            arm_ids = list(range(min(world, len(ARM_SPECS))))
        if rank < len(arm_ids):
            my_spec = ARM_SPECS[arm_ids[rank]]
            my_res = _run_single_arm(my_spec, shared_dir, args, device, smoke_mode)
            done_tmp = os.path.join(shared_dir, f"done_rank{rank}.pkl.tmp")
            done_dst = os.path.join(shared_dir, f"done_rank{rank}.pkl")
            with open(done_tmp, "wb") as f:
                pickle.dump(my_res, f)
            os.replace(done_tmp, done_dst)

        # Phase C: Rank 0 waits cleanly via filesystem polling, reports full table + paired bootstrap SEs, exports best
        if rank == 0:
            active_ranks = list(range(min(world, len(arm_ids))))
            deadline = t_wall0 + (180.0 if smoke_mode else float(args.screen_total_deadline))
            results = {}
            while len(results) < len(active_ranks) and time.perf_counter() < deadline:
                for r in active_ranks:
                    if r in results:
                        continue
                    p = os.path.join(shared_dir, f"done_rank{r}.pkl")
                    if os.path.exists(p):
                        with open(p, "rb") as f:
                            results[r] = pickle.load(f)
                if len(results) < len(active_ranks):
                    time.sleep(0.5)

            ordered = [results[r] for r in sorted(results.keys())]
            ctrl = next((x for x in ordered if x["arm_id"] == 0), ordered[0])

            print("\n=== [B][15m] 8-ARM /data/train/extra/ CURATION & SCHEMA-NORM SUMMARY (val_indep = 160 UNSEEN REPOS) ===", flush=True)
            print(
                f"{'Arm':<24} {'Steps':>5} {'Ex%':>5} {'TgtP':>5} {'tok/s':>7} {'BestCand':<14} "
                f"{'FinalVal':>8} {'PostVal':>8} {'dPost(SE)':>16} {'dSyn(SE)':>16} {'dCpy(SE)':>16} {'Gap':>8}",
                flush=True,
            )
            summary_rows = []
            by_id = {r["arm_id"]: r for r in ordered}
            for r in ordered:
                dt, st = paired_bootstrap_delta(r["val_indep_post_raw"], ctrl["val_indep_post_raw"], "total")
                ds, ss = paired_bootstrap_delta(r["val_indep_post_raw"], ctrl["val_indep_post_raw"], "synth")
                dc, sc = paired_bootstrap_delta(r["val_indep_post_raw"], ctrl["val_indep_post_raw"], "copy")
                print(
                    f"{r['name']:<24} {r['steps']:>5d} {100*r['extra_frac_actual']:>4.0f}% {r['target_passes']:>4.2f}x "
                    f"{r['tok_per_s']/1e3:>6.1f}k {r['best_cand']:<14} {r['final']['val_tot']:>8.5f} {r['post']['val_tot']:>8.5f} "
                    f"{dt:>+8.5f}({st:.5f}) {ds:>+8.5f}({ss:.5f}) {dc:>+8.5f}({sc:.5f}) {r['post']['gap']:>+8.5f}",
                    flush=True,
                )
                row = {k: v for k, v in r.items() if k not in ("val_indep_final_raw", "val_indep_post_raw", "model_cfg")}
                row["delta_vs_ctrl"] = {
                    "post_tot": round(dt, 5), "post_tot_se": round(st, 5),
                    "post_syn": round(ds, 5), "post_syn_se": round(ss, 5),
                    "post_cpy": round(dc, 5), "post_cpy_se": round(sc, 5),
                }
                summary_rows.append(row)

            # Direct paired-bootstrap causal contrasts across the 8-arm matrix
            contrasts = [
                ("1. Naive 87% a+b1..b5 vs Target-Only", 1, 0),
                ("2. Curated res1+<think> vs Naive raw", 2, 1),
                ("3. WSD Cooldown Anneal vs Constant 75%", 3, 2),
                ("4. Pure extra/a vs a+b1/b4/b3 (WSD)",    4, 3),
                ("5. +Schema-Norm c11/c12/c8 vs a+b_good", 5, 3),
                ("6. +Multilingual Balance vs Byte-0 Seq", 6, 5),
                ("7. +Smooth Ramp + 1-sqrt/BEMA/Twin",     7, 6),
            ]
            print("\n=== PAIRWISE CAUSAL CONTRASTS (val_indep POST, negative = improvement) ===", flush=True)
            for label, a_i, b_i in contrasts:
                if a_i in by_id and b_i in by_id:
                    dt, st = paired_bootstrap_delta(by_id[a_i]["val_indep_post_raw"], by_id[b_i]["val_indep_post_raw"], "total")
                    ds, ss = paired_bootstrap_delta(by_id[a_i]["val_indep_post_raw"], by_id[b_i]["val_indep_post_raw"], "synth")
                    dc, sc = paired_bootstrap_delta(by_id[a_i]["val_indep_post_raw"], by_id[b_i]["val_indep_post_raw"], "copy")
                    print(
                        f"  {label:<42} dTot={dt:>+8.5f}±{st:.5f}  dSyn={ds:>+8.5f}±{ss:.5f}  dCpy={dc:>+8.5f}±{sc:.5f}",
                        flush=True,
                    )

            # Print 13-candidate BEMA tables for all Sphere-BEMA arms
            for r in ordered:
                if len(r["cand_table"]) > 2:
                    print(f"\n--- Candidate Ablation ({r['name']}, selected={r['best_cand']}) ---", flush=True)
                    for cn, cv in r["cand_table"].items():
                        print(
                            f"  {cn:<14} val_sel={cv['val_sel']:.5f} val_indep={cv['val_indep']:.5f} "
                            f"(syn={cv['val_syn']:.5f}, cpy={cv['val_cpy']:.5f})",
                            flush=True,
                        )

            # Export winning arm strictly by val_sel_post (zero val_indep leakage!)
            winner = min(ordered, key=lambda x: x["val_sel_post"])
            shutil.copy2(winner["ckpt_path"], os.path.join(args.out, "model.pt"))
            cfg_out = {
                "model": winner["model_cfg"],
                "tokenizer_path": tok_src_path,
                "dyn_eval": {"enabled": False},
                "hybrid_dyn_eval": {"enabled": False},
                "copy_mixer": {"enabled": False},
                "train_summary": {
                    "mode": "screen15m_8arm",
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "winner_arm": winner["name"],
                    "winner_val_sel": winner["val_sel_post"],
                    "winner_val_indep": winner["post"]["val_tot"],
                    "arms": summary_rows,
                },
            }
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            with open(os.path.join(args.out, "screen15m_results.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out["train_summary"], f, indent=2)
            print(
                f"\n[screen15m DONE] exported winner={winner['name']} (val_sel={winner['val_sel_post']:.5f}, "
                f"val_indep={winner['post']['val_tot']:.5f}) total_wall={time.perf_counter()-t_wall0:.1f}s",
                flush=True,
            )
    finally:
        if rank == 0 and shared_dir and os.path.isdir(shared_dir):
            time.sleep(1.0)
            shutil.rmtree(shared_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
