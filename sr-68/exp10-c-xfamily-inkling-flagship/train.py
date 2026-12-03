"""Cross-family sequential ensemble trainer (`MHGAU-24L-exp10` + `18L` & `24L` `Inkling2-Hydra`).

Trains heterogeneous pure-static causal LMs sharing one `CopyTikTok` tokenizer
(`V=32,768` + `SystemBodyMacro`) and one deterministic unseen-repo `/data/train`
holdout split, then calibrates Hybrid Linear + PoE (`weights`, `inv_temps`, `beta_geo`)
and dual-stage repo-disjoint split-half-gated `id_inv_tau` (`member` + `ensemble`)
with exact parity against `model._CrossFamilyEnsembleM.logits`.
"""

import os
import tempfile

# Isolate per-process, per-rank /tmp JIT caches + TMPDIR (avoid overlayfs EPERM in Inductor cpp_builder,
# nanotb/394) + expandable CUDA allocator BEFORE importing torch/triton.
if not os.environ.get("_NANOTB_JIT_INIT"):
    _local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
    _jit_root = f"/tmp/nanotb_jit_{os.getpid()}_r{_local_rank_env}"
    for _sub in ("tmp", "triton", "inductor", "torch_ext"):
        os.makedirs(f"{_jit_root}/{_sub}", mode=0o755, exist_ok=True)
    os.environ["TMPDIR"] = f"{_jit_root}/tmp"
    tempfile.tempdir = f"{_jit_root}/tmp"
    os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ["_NANOTB_JIT_INIT"] = "1"

import argparse
import gc
import json
import math
import shutil
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import model as XF
import train_inkling as TI
import train_mhgau as TM


def _reset_member_compile_state():
    """Clear compiled hooks, Dynamo caches, Fourier buffers, and unused CUDA segments between heterogeneous members."""
    try:
        TI.M.uncompile_blocks()
        TI.OZ.uncompile_optim_helpers()
        TM.OZ.uncompile_optim_helpers()
    except Exception:
        pass
    try:
        import inkling_attn_fourier as _IAF
        _IAF._FourierSplitBandAttn._DLOG_BUF.clear()
        _IAF._DCT_BASIS_CACHE.clear()
        _IAF._DCT_CARRIER_CACHE.clear()
    except Exception:
        pass
    try:
        torch._dynamo.reset()
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

CAL_INV_TEMPS = (0.88, 0.92, 0.96, 1.00, 1.04, 1.08, 1.12, 1.16)
BETA_GEO_GRID = (0.0, 0.15, 0.30, 0.45, 0.60, 0.80, 1.0)
ID_TAU_PSEUDO_MS = (24.0, 48.0, 96.0, 192.0, 384.0)
ID_TAU_REPO_CAP = 8.0


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--preset", type=str, default="k3_6h", choices=("k2_ink_fast", "k2_fast", "k3_6h"))
    ap.add_argument("--target_train_wall", type=float, default=20850.0)
    ap.add_argument("--m0_frac", type=float, default=0.33)
    ap.add_argument("--holdout_docs", type=int, default=112)
    ap.add_argument("--cal_id_tau", type=int, default=1)
    # Inkling2-Hydra v2.7 locked toggles (`nanotb/399` WSD-0.78 + M1 ar_reset=1 + M2 nanotb/447 ar_reset=0 BoundFull[L3,L9] + A3_rcap8_refit)
    ap.add_argument("--ink_layers", type=int, default=18)
    ap.add_argument("--ink_hidden", type=int, default=1024)
    ap.add_argument("--ink_mlp_dim", type=int, default=3072)
    ap.add_argument("--ink_attn_res_block", type=int, default=3)
    ap.add_argument("--ink_ar_reset_boundary", type=int, default=1)
    ap.add_argument("--ink_full_attn_offset", type=int, default=3)
    # Member 2 (k3_6h) Wide-12L x D=1536 Inkling2-Hydra (nanotb/447 sr-06/exp05 0.137631 #1 60m recipe: H=24/4, mlp=4608, lr_mult=0.86, blk=3, ar_reset=0, off=3 -> L3,L9)
    ap.add_argument("--ink_m2_layers", type=int, default=12)
    ap.add_argument("--ink_m2_hidden", type=int, default=1536)
    ap.add_argument("--ink_m2_mlp_dim", type=int, default=4608)
    ap.add_argument("--ink_m2_heads", type=int, default=24)
    ap.add_argument("--ink_m2_kv_heads", type=int, default=4)
    ap.add_argument("--ink_m2_attn_res_block", type=int, default=3)
    ap.add_argument("--ink_m2_ar_reset_boundary", type=int, default=0)
    ap.add_argument("--ink_m2_full_attn_offset", type=int, default=3)
    ap.add_argument("--ink_m2_lr_mult", type=float, default=0.86)
    ap.add_argument("--ink_m2_stage2_end", type=float, default=0.76)
    ap.add_argument("--ink_m2_ngram_orders", type=str, default="2,3")
    ap.add_argument("--ink_fourier_rel_near", type=int, default=64)
    ap.add_argument("--ink_fourier_rel_freqs", type=int, default=32)
    ap.add_argument("--ink_win_mode", type=str, default="qmc_prop", choices=("qmc_prop", "argdense", "uniform"))
    ap.add_argument("--ink_qmc_gamma", type=float, default=2.0)
    ap.add_argument("--ink_qmc_alpha", type=float, default=0.02)
    ap.add_argument("--ink_argdense_k", type=int, default=3)
    ap.add_argument("--ink_wsd_decay", type=float, default=0.78)
    ap.add_argument("--ink_ngram_mem", type=int, default=1)
    ap.add_argument("--ink_ngram_init_std", type=float, default=0.01)
    ap.add_argument("--ink_use_smear", type=int, default=1)
    ap.add_argument("--ink_use_sublayer_scale", type=int, default=1)
    ap.add_argument("--ink_attn_scale_init", type=float, default=2.0)
    ap.add_argument("--ink_mlp_scale_init", type=float, default=0.5)
    ap.add_argument("--ink_mlp_down_radius", type=float, default=1.0)
    ap.add_argument("--ink_lexmix_mode", type=str, default="boundary8", choices=("none", "boundary8", "full", "all"))
    ap.add_argument("--ink_lexmix_gate_dim", type=int, default=32)
    ap.add_argument("--ink_lexmix_gate_bias", type=float, default=-1.5)
    ap.add_argument("--ink_use_head_bias", type=int, default=1)
    ap.add_argument("--ink_head_bias_mass", type=float, default=8.0)
    ap.add_argument("--ink_args_bias_repo_balance", type=int, default=1)
    ap.add_argument("--ink_logit_softcap", type=str, default="none", choices=("none", "tanh30", "asym23"))
    ap.add_argument("--ink_z_loss", type=float, default=2e-4)
    ap.add_argument("--ink_stage3_double_batch", type=int, default=0)
    ap.add_argument("--ink_stage3_grad_accum", type=int, default=1)
    # Smoke / local override args
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--compile", type=int, default=1)
    return ap.parse_args()


def _build_cal_windows(cal_docs: list, T: int, bos_id: int, eos_id: int, max_windows: int = 2):
    """Build stride-matched eval windows with `<tool_args>` (`cat in {6, 7}`) target positions + repo IDs."""
    stride = max(1, T // 2)
    windows = []
    for doc_i, item in enumerate(cal_docs):
        if len(item) >= 3:
            toks, cats, rid = item[0], item[1], int(item[2])
        else:
            toks, cats, rid = item[0], item[1], int(doc_i)
        L = int(len(toks))
        if L < 3:
            continue
        starts = list(range(0, max(1, L - T + 1), stride))
        if not starts:
            starts = [0]
        doc_wins = []
        for s0 in starts:
            s1 = min(L, s0 + T)
            w_len = s1 - s0
            if w_len < 3:
                continue
            c_slice = cats[s0:s1]
            # Avoid double-counting overlapped prefix (exact parity with `nanotb.score`)
            sf = 0 if s0 == 0 else min(stride, w_len - 1)
            # Target at index p (0..w_len-2) predicts token at index p+1 (1..w_len-1)
            c_tgt = c_slice[1:]
            is_arg = (c_tgt == 6) | (c_tgt == 7)
            if sf > 0:
                is_arg[: max(0, sf - 1)] = False
            arg_pos = np.nonzero(is_arg)[0]
            if len(arg_pos) == 0:
                continue
            doc_wins.append((toks[s0:s1], arg_pos.astype(np.int64), rid))
            if len(doc_wins) >= max_windows:
                break
        windows.extend(doc_wins)
    return windows


@torch.no_grad()
def _solve_newton_id_inv_tau_dist(
    chunks: list,
    V: int,
    g0: float,
    device: torch.device,
    use_ddp: bool,
    pseudo_ms=ID_TAU_PSEUDO_MS,
    n_newton: int = 6,
    n_repos: int = 1,
    repo_cap: float = ID_TAU_REPO_CAP,
) -> torch.Tensor:
    """Distributed exact 1D Newton solver for flat-EB `id_inv_tau` with per-(repo, x_id) evidence cap."""
    K_c = len(pseudo_ms)
    s_mat = torch.full((K_c, V), float(g0), dtype=torch.float64, device=device)
    lams = torch.tensor(pseudo_ms, dtype=torch.float64, device=device).unsqueeze(1)
    s_lo, s_hi = 0.72 * float(g0), 1.38 * float(g0)

    n_rp = max(1, int(n_repos))
    use_cap = (repo_cap is not None) and (float(repo_cap) > 0.0)
    if use_cap:
        cnt_flat = torch.zeros(n_rp * V, dtype=torch.int64, device=device)
        for ch in chunks:
            x_c, r_i = ch[2], int(ch[3])
            if x_c.numel() > 0:
                cnt_flat.scatter_add_(0, x_c + (r_i * V), torch.ones_like(x_c, dtype=torch.int64))
        if use_ddp:
            dist.all_reduce(cnt_flat, op=dist.ReduceOp.SUM)
    else:
        cnt_flat = None

    sub_rows = 1024
    cap_f = float(repo_cap) if use_cap else 0.0
    for _ in range(int(n_newton)):
        gh = torch.zeros((2, K_c, V), dtype=torch.float64, device=device)
        for ch in chunks:
            z0_c, zt_c, x_c, r_i = ch[0], ch[1], ch[2], int(ch[3])
            n_r = int(x_c.numel())
            r_off = r_i * V
            for r0 in range(0, n_r, sub_rows):
                r1 = min(n_r, r0 + sub_rows)
                zf = z0_c[r0:r1].float()
                zt = zt_c[r0:r1]
                ic = x_c[r0:r1]
                if cnt_flat is not None:
                    rc = cnt_flat.index_select(0, ic + r_off).to(torch.float64).clamp_min(1.0)
                    wc = torch.clamp(cap_f / rc, max=1.0)
                else:
                    wc = None
                for ki in range(K_c):
                    sc = s_mat[ki].index_select(0, ic).float()
                    w = torch.exp((zf * sc.unsqueeze(-1)).clamp_max(0.0))
                    Zs = w.sum(dim=-1).clamp_min(1e-30)
                    wz = w * zf
                    mu = wz.sum(dim=-1) / Zs
                    var = ((wz * zf).sum(dim=-1) / Zs - mu.square()).clamp_min(0.0)
                    g_val = (mu - zt).to(torch.float64)
                    h_val = var.to(torch.float64)
                    if wc is not None:
                        g_val = g_val * wc
                        h_val = h_val * wc
                    gh[0, ki].scatter_add_(0, ic, g_val)
                    gh[1, ki].scatter_add_(0, ic, h_val)
        if use_ddp:
            dist.all_reduce(gh, op=dist.ReduceOp.SUM)
        step = (gh[0] + lams * (s_mat - float(g0))) / (gh[1] + lams).clamp_min(1e-6)
        s_mat = (s_mat - step.clamp(-0.20, 0.20)).clamp(s_lo, s_hi)

    if cnt_flat is not None:
        del cnt_flat
    return s_mat


@torch.no_grad()
def _fit_and_gate_id_inv_tau_dist(
    fit_chunks: list,
    sel_chunks: list,
    V: int,
    g0: float,
    device: torch.device,
    use_ddp: bool,
    rank: int = 0,
    pseudo_ms=ID_TAU_PSEUDO_MS,
    n_newton: int = 6,
    min_gain_full: float = 2e-4,
    min_gain_half: float = 1e-4,
    n_repos: int = 1,
    repo_cap: float = ID_TAU_REPO_CAP,
    refit_all: bool = True,
):
    """Distributed exact 1D Newton solver for flat-EB per-input-token `id_inv_tau` with
    repo-capped evidence (`repo_cap=8.0`), split-half OOS gate, and optional `fit+sel` refit.
    Returns `(vec_fit_only, vec_final, info)`.
    """
    loc_fit_n = sum(int(c[2].numel()) for c in fit_chunks)
    loc_sel_n = sum(int(c[2].numel()) for c in sel_chunks)
    cnt_t = torch.tensor([loc_fit_n, loc_sel_n], dtype=torch.int64, device=device)
    if use_ddp:
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
    tot_fit_n, tot_sel_n = int(cnt_t[0].item()), int(cnt_t[1].item())
    if tot_fit_n < 64 or tot_sel_n < 64:
        return None, None, {"accepted": False, "reason": f"too_few_tokens(fit={tot_fit_n},sel={tot_sel_n})"}

    K_c = len(pseudo_ms)
    s_mat = _solve_newton_id_inv_tau_dist(
        fit_chunks, V, g0, device, use_ddp,
        pseudo_ms=pseudo_ms, n_newton=n_newton, n_repos=n_repos, repo_cap=repo_cap,
    )

    # Exact repo-disjoint split-half OOS gate on `sel_chunks`
    # Index 0 = constant scalar `g0`, indices 1..K_c = `s_mat[0..K_c-1]`
    base_vec = torch.full((V,), float(g0), dtype=torch.float32, device=device)
    cand_vecs = [base_vec] + [s_mat[ki].to(torch.float32) for ki in range(K_c)]
    stats = torch.zeros((K_c + 1, 4), dtype=torch.float64, device=device)
    sub_rows = 1024
    for z0_c, zt_c, x_c, _r_i, bytes_sum, is_even in sel_chunks:
        col_nll = 0 if is_even else 2
        col_b = 1 if is_even else 3
        stats[:, col_b] += float(bytes_sum)
        n_r = int(x_c.numel())
        for r0 in range(0, n_r, sub_rows):
            r1 = min(n_r, r0 + sub_rows)
            zf = z0_c[r0:r1].float()
            zt = zt_c[r0:r1]
            ic = x_c[r0:r1]
            for ci, cvec in enumerate(cand_vecs):
                sc = cvec.index_select(0, ic)
                lse = torch.logsumexp(zf * sc.unsqueeze(-1), dim=-1)
                stats[ci, col_nll] += float((lse - zt * sc).sum().item())
    if use_ddp:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)

    ln2 = math.log(2.0)
    st = stats.cpu().numpy()
    be_tot = float(st[0, 1])
    bo_tot = float(st[0, 3])
    bf_tot = be_tot + bo_tot
    if bf_tot <= 0.0:
        return None, None, {"accepted": False, "reason": "zero_sel_bytes"}

    def _row_bpbs(ci: int):
        bf = float(st[ci, 0] + st[ci, 2]) / (ln2 * bf_tot)
        be = (float(st[ci, 0]) / (ln2 * be_tot)) if be_tot > 0.0 else bf
        bo = (float(st[ci, 2]) / (ln2 * bo_tot)) if bo_tot > 0.0 else bf
        return bf, be, bo

    base_f, base_e, base_o = _row_bpbs(0)
    best_ci = 0
    best_f = base_f
    cand_log = {}
    for ki in range(K_c):
        ci = ki + 1
        bf, be, bo = _row_bpbs(ci)
        gf = base_f - bf
        ge = base_e - be
        go = base_o - bo
        passed = (gf >= min_gain_full) and (be_tot <= 0.0 or ge >= min_gain_half) and (bo_tot <= 0.0 or go >= min_gain_half)
        cand_log[f"m{int(pseudo_ms[ki])}"] = {
            "bpb": round(bf, 6), "gf": round(gf, 6), "ge": round(ge, 6), "go": round(go, 6), "pass": bool(passed),
        }
        if passed and bf < best_f:
            best_f = bf
            best_ci = ci

    # Broadcast rank-0 gate decision so all ranks stay in 100% collective lockstep before optional refit
    if use_ddp:
        cbox = [int(best_ci)]
        dist.broadcast_object_list(cbox, src=0)
        best_ci = int(cbox[0])

    if best_ci > 0:
        best_m = float(pseudo_ms[best_ci - 1])
        vec_fit = cand_vecs[best_ci].detach().cpu().contiguous()
        if refit_all:
            s_refit = _solve_newton_id_inv_tau_dist(
                list(fit_chunks) + list(sel_chunks), V, g0, device, use_ddp,
                pseudo_ms=(best_m,), n_newton=n_newton, n_repos=n_repos, repo_cap=repo_cap,
            )
            vec_final = s_refit[0].to(torch.float32).detach().cpu().contiguous()
        else:
            vec_final = vec_fit
        bf, be, bo = _row_bpbs(best_ci)
        return vec_fit, vec_final, {
            "accepted": True,
            "g0": round(float(g0), 4),
            "pseudo_m": best_m,
            "repo_cap": float(repo_cap),
            "refit_all": bool(refit_all),
            "base_sel_bpb": round(base_f, 6),
            "sel_bpb": round(bf, 6),
            "gain_full": round(base_f - bf, 6),
            "gain_even": round(base_e - be, 6),
            "gain_odd": round(base_o - bo, 6),
            "fit_toks": tot_fit_n,
            "sel_toks": tot_sel_n,
            "cands": cand_log,
        }
    return None, None, {
        "accepted": False,
        "g0": round(float(g0), 4),
        "repo_cap": float(repo_cap),
        "base_sel_bpb": round(base_f, 6),
        "fit_toks": tot_fit_n,
        "sel_toks": tot_sel_n,
        "cands": cand_log,
    }


@torch.no_grad()
def calibrate_cross_family_ensemble(
    out_dir: str,
    member_records: list[dict],
    cal_path: str,
    device: torch.device,
    rank: int,
    world: int,
    use_ddp: bool,
    smoke: bool = False,
    fit_id_tau: bool = True,
):
    """Exact 3-stage OOS calibration strictly on held-out unseen `/data/train` repos:
    Stage A: scalar `(weights, inv_temps)` -> Stage A2: per-member split-half-gated `id_inv_tau`
    -> Stage B: exact `beta_geo` sweep -> Stage C: post-ensemble split-half-gated `ens_id_inv_tau`.
    """
    K = len(member_records)
    default_w = [round(1.0 / K, 4)] * K
    default_w[-1] = round(1.0 - sum(default_w[:-1]), 4)
    default_t = [1.0] * K
    default_bg = 0.0
    default_mtau = [None] * K
    default_etau = None

    cal_payload = None
    load_err = None
    if rank == 0:
        try:
            if os.path.isfile(cal_path):
                cal_payload = torch.load(cal_path, map_location="cpu", weights_only=False)
        except Exception as exc:
            traceback.print_exc()
            load_err = repr(exc)
    if use_ddp:
        box = [cal_payload, load_err]
        dist.broadcast_object_list(box, src=0)
        cal_payload, load_err = box[0], box[1]
    if load_err is not None or not cal_payload or not cal_payload.get("docs"):
        return default_w, default_t, default_bg, default_mtau, default_etau, {"fitted": False, "reason": load_err or "no_cal_docs"}

    tok = XF.CopyTikTok.load(os.path.join(out_dir, "custom_tok.json"))
    tok_bytes = np.array([len(b) for b in tok.pb], dtype=np.int32)
    T_cal = int(cal_payload["seq_len"])
    bos_id = int(cal_payload["bos_id"])
    eos_id = int(cal_payload["eos_id"])
    windows = _build_cal_windows(cal_payload["docs"], T_cal, bos_id, eos_id, max_windows=(1 if smoke else 2))
    if not windows:
        return default_w, default_t, default_bg, default_mtau, default_etau, {"fitted": False, "reason": "no_arg_windows"}

    # Deterministic repo-disjoint split for Stage A2 / Stage C `id_inv_tau`:
    # split_code: 0 = fit_repos (~50%), 1 = sel_even_repos (~25%), 2 = sel_odd_repos (~25%)
    uniq_rids = sorted({int(w[2]) for w in windows})
    rid_to_idx = {rid: ui for ui, rid in enumerate(uniq_rids)}
    n_repos = max(1, len(uniq_rids))
    rid_to_split = {}
    for ui, rid in enumerate(uniq_rids):
        if (ui % 2) == 0:
            rid_to_split[rid] = 0
        else:
            rid_to_split[rid] = 1 if (((ui // 2) % 2) == 0) else 2
    can_split_id_tau = bool(fit_id_tau and len(uniq_rids) >= 2)

    local_windows = windows[rank::world]
    members = [XF.load_member(out_dir, mem, tok, device) for mem in member_records]
    for m in members:
        m.eval()
    V = int(members[0].vocab)

    # Stage A: Collect per-member exact `<tool_args>` log-probs across `CAL_INV_TEMPS`
    it_t = torch.tensor(CAL_INV_TEMPS, dtype=torch.float32, device=device)
    local_member_lps = [[] for _ in range(K)]
    local_bytes = 0
    for ids_np, arg_pos, _rid in local_windows:
        x_np = np.asarray(ids_np[:-1], dtype=np.int64)
        y_np = np.asarray(ids_np[1:], dtype=np.int64)
        y_arg = y_np[arg_pos]
        valid = (y_arg >= 0) & (y_arg < len(tok_bytes))
        if not np.any(valid):
            continue
        arg_pos_v = arg_pos[valid]
        y_arg_v = y_arg[valid]
        local_bytes += int(tok_bytes[y_arg_v].sum())

        x_t = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.long)
        pos_t = torch.from_numpy(arg_pos_v).to(device=device, dtype=torch.long)
        tgt_t = torch.from_numpy(y_arg_v).to(device=device, dtype=torch.long)
        for k, m in enumerate(members):
            h = m.compute_hidden(x_t)
            h_sel = h.index_select(0, pos_t)
            W_t = m.get_head_t(h_sel.dtype)
            z = (h_sel @ W_t).float()
            z = m.apply_logit_post(z)
            cols = []
            for ti in range(len(CAL_INV_TEMPS)):
                zs = z * it_t[ti]
                lp = F.log_softmax(zs, dim=-1).gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1)
                cols.append(lp)
            local_member_lps[k].append(torch.stack(cols, dim=-1).cpu().numpy().astype(np.float32))
            del h, h_sel, z

    local_cat = [
        (np.concatenate(parts, axis=0) if parts else np.zeros((0, len(CAL_INV_TEMPS)), dtype=np.float32))
        for parts in local_member_lps
    ]
    if use_ddp:
        gathered = [None] * world
        dist.all_gather_object(gathered, (local_cat, int(local_bytes)))
    else:
        gathered = [(local_cat, int(local_bytes))]

    fit_res = None
    if rank == 0:
        try:
            tot_bytes = sum(g[1] for g in gathered)
            all_lps = [
                np.concatenate([g[0][k] for g in gathered if g[0][k].shape[0] > 0], axis=0)
                if any(g[0][k].shape[0] > 0 for g in gathered)
                else np.zeros((0, len(CAL_INV_TEMPS)), dtype=np.float32)
                for k in range(K)
            ]
            bw, bt, info = TM.fit_ensemble_weights_and_temps(all_lps, tot_bytes, CAL_INV_TEMPS)
            fit_res = (bw, bt, info, int(tot_bytes))
        except Exception as exc:
            traceback.print_exc()
            fit_res = (default_w, default_t, {"fitted": False, "error": repr(exc)}, 0)
    if use_ddp:
        fbox = [fit_res]
        dist.broadcast_object_list(fbox, src=0)
        fit_res = fbox[0]
    best_w, best_t, cal_info, tot_bytes = fit_res

    z_store_dtype = torch.float16 if (device.type == "cuda" and V > 4096) else torch.float32
    max_tok_per_rank = 80000

    # Stage A2: Per-member flat-EB `id_inv_tau` with repo-capped evidence (`cap=8.0`),
    # strict repo-disjoint split-half OOS gate, and `fit+sel` refit of accepted `pseudo_m`.
    member_id_inv_taus_fit = [None] * K
    member_id_inv_taus_final = [None] * K
    if can_split_id_tau and cal_info.get("fitted", False) and tot_bytes > 0:
        mem_tau_logs = []
        for k, m in enumerate(members):
            fit_chunks = []
            sel_chunks = []
            n_fit_acc = 0
            n_sel_acc = 0
            for ids_np, arg_pos, rid in local_windows:
                r_idx = rid_to_idx[int(rid)]
                sp = rid_to_split[int(rid)]
                if sp == 0 and n_fit_acc >= max_tok_per_rank:
                    continue
                if sp != 0 and n_sel_acc >= max_tok_per_rank:
                    continue
                x_np = np.asarray(ids_np[:-1], dtype=np.int64)
                y_np = np.asarray(ids_np[1:], dtype=np.int64)
                y_arg = y_np[arg_pos]
                valid = (y_arg >= 0) & (y_arg < len(tok_bytes))
                if not np.any(valid):
                    continue
                arg_pos_v = arg_pos[valid]
                y_arg_v = y_arg[valid]
                x_arg_v = x_np[arg_pos_v]
                x_t = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.long)
                pos_t = torch.from_numpy(arg_pos_v).to(device=device, dtype=torch.long)
                tgt_t = torch.from_numpy(y_arg_v).to(device=device, dtype=torch.long)
                x_arg_t = torch.from_numpy(x_arg_v).to(device=device, dtype=torch.long)

                h = m.compute_hidden(x_t)
                h_sel = h.index_select(0, pos_t)
                W_t = m.get_head_t(h_sel.dtype)
                z = m.apply_logit_post((h_sel @ W_t).float())
                z_max = z.max(dim=-1, keepdim=True).values
                z0_f32 = z - z_max
                z0_tgt = z0_f32.gather(1, tgt_t.unsqueeze(-1)).squeeze(-1).contiguous()
                z0_st = z0_f32.clamp_min(-60.0).to(z_store_dtype).contiguous()
                if sp == 0:
                    fit_chunks.append((z0_st, z0_tgt, x_arg_t, r_idx))
                    n_fit_acc += int(x_arg_t.numel())
                else:
                    sel_chunks.append((z0_st, z0_tgt, x_arg_t, r_idx, float(tok_bytes[y_arg_v].sum()), sp == 1))
                    n_sel_acc += int(x_arg_t.numel())
                del h, h_sel, z, z_max, z0_f32

            m_vec_fit, m_vec_final, m_info = _fit_and_gate_id_inv_tau_dist(
                fit_chunks, sel_chunks, V, g0=float(best_t[k]), device=device, use_ddp=use_ddp,
                rank=rank, n_repos=n_repos, repo_cap=ID_TAU_REPO_CAP, refit_all=True,
            )
            member_id_inv_taus_fit[k] = m_vec_fit
            member_id_inv_taus_final[k] = m_vec_final
            mem_tau_logs.append(m_info)
            del fit_chunks, sel_chunks
            if device.type == "cuda":
                torch.cuda.empty_cache()
        cal_info["member_id_inv_tau"] = mem_tau_logs

    # Stage B: Exact 1-pass `beta_geo` sweep over all `BETA_GEO_GRID` values (uses fit-only `member_id_inv_taus_fit`)
    best_bg = 0.0
    if cal_info.get("fitted", False) and tot_bytes > 0:
        w_sum = sum(float(x) for x in best_w)
        w_norm = [float(x) / w_sum for x in best_w] if w_sum > 0.0 else [1.0 / K] * K
        log_w = [math.log(max(1e-12, x)) for x in w_norm]
        m_taus_dev = [
            (v.to(device=device, dtype=torch.float32) if v is not None else None)
            for v in member_id_inv_taus_fit
        ]
        bg_stats = torch.zeros((len(BETA_GEO_GRID), 2), dtype=torch.float64, device=device)
        sub_c = 2048
        for ids_np, arg_pos, _rid in local_windows:
            x_np = np.asarray(ids_np[:-1], dtype=np.int64)
            y_np = np.asarray(ids_np[1:], dtype=np.int64)
            y_arg = y_np[arg_pos]
            valid = (y_arg >= 0) & (y_arg < len(tok_bytes))
            if not np.any(valid):
                continue
            arg_pos_v = arg_pos[valid]
            y_arg_v = y_arg[valid]
            x_arg_v = x_np[arg_pos_v]
            b_win = float(tok_bytes[y_arg_v].sum())
            bg_stats[:, 1] += b_win

            x_t = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.long)
            pos_t = torch.from_numpy(arg_pos_v).to(device=device, dtype=torch.long)
            tgt_t = torch.from_numpy(y_arg_v).to(device=device, dtype=torch.long)
            x_arg_t = torch.from_numpy(x_arg_v).to(device=device, dtype=torch.long)

            h_sels = []
            W_ts = []
            for m in members:
                h = m.compute_hidden(x_t)
                h_sels.append(h.index_select(0, pos_t))
                W_ts.append(m.get_head_t(h.dtype))
                del h

            n_a = int(pos_t.numel())
            for r0 in range(0, n_a, sub_c):
                r1 = min(n_a, r0 + sub_c)
                ic = x_arg_t[r0:r1]
                tc = tgt_t[r0:r1]
                g_view = None
                l_view = None
                for k, m in enumerate(members):
                    z = m.apply_logit_post((h_sels[k][r0:r1] @ W_ts[k]).float())
                    if m_taus_dev[k] is not None:
                        z.mul_(m_taus_dev[k].index_select(0, ic).unsqueeze(-1))
                    elif best_t[k] != 1.0:
                        z.mul_(float(best_t[k]))
                    lp = F.log_softmax(z, dim=-1)
                    if k == 0:
                        g_view = lp * w_norm[k]
                        l_view = lp + log_w[k]
                    else:
                        g_view.add_(lp, alpha=w_norm[k])
                        torch.logaddexp(l_view, lp + log_w[k], out=l_view)
                    del z, lp
                geo_lp = F.log_softmax(g_view, dim=-1)
                for bi, bg in enumerate(BETA_GEO_GRID):
                    if bg <= 0.0:
                        mix_lp = l_view
                    elif bg >= 1.0:
                        mix_lp = geo_lp
                    else:
                        mix_lp = torch.logaddexp(
                            l_view + math.log(max(1e-12, 1.0 - bg)),
                            geo_lp + math.log(max(1e-12, bg)),
                        )
                    bg_stats[bi, 0] += float(F.cross_entropy(mix_lp, tc, reduction="sum").item())
                del g_view, l_view, geo_lp
            del h_sels, W_ts

        if use_ddp:
            dist.all_reduce(bg_stats, op=dist.ReduceOp.SUM)
        bgs = bg_stats.cpu().numpy()
        ln2 = math.log(2.0)
        bg_bpbs = {}
        best_bpb = 999.0
        for bi, bg in enumerate(BETA_GEO_GRID):
            g_nll, g_b = float(bgs[bi, 0]), float(bgs[bi, 1])
            bpb = (g_nll / (ln2 * g_b)) if g_b > 0.0 else 999.0
            bg_bpbs[f"{bg:.2f}"] = round(bpb, 6)
            if bpb < best_bpb - 1e-6:
                best_bpb = bpb
                best_bg = float(bg)
        cal_info["beta_geo_sweep"] = bg_bpbs
        cal_info["beta_geo"] = float(best_bg)
        cal_info["ens_hybrid_val_bpb"] = round(best_bpb, 6)
        del m_taus_dev

    # Stage C: Post-ensemble flat-EB `ens_id_inv_tau` via exact `_CrossFamilyEnsembleM.logits` (`0.00e+00` parity!)
    # Zero-leakage OOS gating uses fit-only `member_id_inv_taus_fit`; if accepted, refits on `fit+sel` using `member_id_inv_taus_final`.
    ens_id_inv_tau = None
    if can_split_id_tau and cal_info.get("fitted", False) and tot_bytes > 0:
        ens_m_fit = XF._CrossFamilyEnsembleM(
            members, best_w, best_t, tok, device, T_cal,
            beta_geo=best_bg, member_id_inv_taus=member_id_inv_taus_fit,
        )
        fit_chunks = []
        sel_chunks = []
        n_fit_acc = 0
        n_sel_acc = 0
        for ids_np, arg_pos, rid in local_windows:
            r_idx = rid_to_idx[int(rid)]
            sp = rid_to_split[int(rid)]
            if sp == 0 and n_fit_acc >= max_tok_per_rank:
                continue
            if sp != 0 and n_sel_acc >= max_tok_per_rank:
                continue
            x_np = np.asarray(ids_np[:-1], dtype=np.int64)
            y_np = np.asarray(ids_np[1:], dtype=np.int64)
            y_arg = y_np[arg_pos]
            valid = (y_arg >= 0) & (y_arg < len(tok_bytes))
            if not np.any(valid):
                continue
            arg_pos_v = arg_pos[valid]
            y_arg_v = y_arg[valid]
            x_arg_v = x_np[arg_pos_v]
            x_t = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.long)
            pos_t = torch.from_numpy(arg_pos_v).to(device=device, dtype=torch.long)
            tgt_t = torch.from_numpy(y_arg_v).to(device=device, dtype=torch.long)
            x_arg_t = torch.from_numpy(x_arg_v).to(device=device, dtype=torch.long)

            lg = ens_m_fit.logits(x_t)[0]
            z = lg.index_select(0, pos_t).float()
            z_max = z.max(dim=-1, keepdim=True).values
            z0_f32 = z - z_max
            z0_tgt = z0_f32.gather(1, tgt_t.unsqueeze(-1)).squeeze(-1).contiguous()
            z0_st = z0_f32.clamp_min(-60.0).to(z_store_dtype).contiguous()
            if sp == 0:
                fit_chunks.append((z0_st, z0_tgt, x_arg_t, r_idx))
                n_fit_acc += int(x_arg_t.numel())
            else:
                sel_chunks.append((z0_st, z0_tgt, x_arg_t, r_idx, float(tok_bytes[y_arg_v].sum()), sp == 1))
                n_sel_acc += int(x_arg_t.numel())
            del lg, z, z_max, z0_f32
        del ens_m_fit

        ens_vec_fit, _, ens_tau_info = _fit_and_gate_id_inv_tau_dist(
            fit_chunks, sel_chunks, V, g0=1.0, device=device, use_ddp=use_ddp,
            rank=rank, n_repos=n_repos, repo_cap=ID_TAU_REPO_CAP, refit_all=False,
        )
        del fit_chunks, sel_chunks
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if ens_tau_info.get("accepted", False):
            best_m_ens = float(ens_tau_info["pseudo_m"])
            ens_m_final = XF._CrossFamilyEnsembleM(
                members, best_w, best_t, tok, device, T_cal,
                beta_geo=best_bg, member_id_inv_taus=member_id_inv_taus_final,
            )
            all_chunks = []
            n_all_acc = 0
            max_all_tok = 2 * max_tok_per_rank
            for ids_np, arg_pos, rid in local_windows:
                if n_all_acc >= max_all_tok:
                    continue
                r_idx = rid_to_idx[int(rid)]
                x_np = np.asarray(ids_np[:-1], dtype=np.int64)
                y_np = np.asarray(ids_np[1:], dtype=np.int64)
                y_arg = y_np[arg_pos]
                valid = (y_arg >= 0) & (y_arg < len(tok_bytes))
                if not np.any(valid):
                    continue
                arg_pos_v = arg_pos[valid]
                y_arg_v = y_arg[valid]
                x_arg_v = x_np[arg_pos_v]
                x_t = torch.from_numpy(x_np).unsqueeze(0).to(device=device, dtype=torch.long)
                pos_t = torch.from_numpy(arg_pos_v).to(device=device, dtype=torch.long)
                tgt_t = torch.from_numpy(y_arg_v).to(device=device, dtype=torch.long)
                x_arg_t = torch.from_numpy(x_arg_v).to(device=device, dtype=torch.long)

                lg = ens_m_final.logits(x_t)[0]
                z = lg.index_select(0, pos_t).float()
                z_max = z.max(dim=-1, keepdim=True).values
                z0_f32 = z - z_max
                z0_tgt = z0_f32.gather(1, tgt_t.unsqueeze(-1)).squeeze(-1).contiguous()
                z0_st = z0_f32.clamp_min(-60.0).to(z_store_dtype).contiguous()
                all_chunks.append((z0_st, z0_tgt, x_arg_t, r_idx))
                n_all_acc += int(x_arg_t.numel())
                del lg, z, z_max, z0_f32

            del ens_m_final, members
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            s_ens_refit = _solve_newton_id_inv_tau_dist(
                all_chunks, V, g0=1.0, device=device, use_ddp=use_ddp,
                pseudo_ms=(best_m_ens,), n_repos=n_repos, repo_cap=ID_TAU_REPO_CAP,
            )
            ens_id_inv_tau = s_ens_refit[0].to(torch.float32).detach().cpu().contiguous()
            ens_tau_info["refit_all"] = True
            del all_chunks
        else:
            ens_id_inv_tau = ens_vec_fit
            del members
        cal_info["ens_id_inv_tau"] = ens_tau_info
    else:
        del members

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best_w, best_t, best_bg, member_id_inv_taus_final, ens_id_inv_tau, cal_info


def main():
    t0 = time.perf_counter()
    args = parse_args()
    use_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    rank = int(os.environ.get("RANK", "0")) if use_ddp else 0
    world = int(os.environ.get("WORLD_SIZE", "1")) if use_ddp else 1

    os.makedirs(args.out, exist_ok=True)
    tok_path = os.path.join(args.out, "custom_tok.json")
    import hashlib as _hl
    _out_tag = _hl.md5(os.path.abspath(args.out).encode("utf-8")).hexdigest()[:8]
    cal_dir = os.path.join("/tmp", f"xfam_cal_seed{args.seed}_{_out_tag}")

    smoke = bool(args.smoke)
    cal_reserve = 30.0 if smoke else (180.0 if args.preset == "k3_6h" else 120.0)
    total_budget = max(60.0, float(args.target_train_wall) - cal_reserve)

    if args.preset == "k3_6h":
        b0 = total_budget * 0.33
        b1 = total_budget * 0.34
        b2 = total_budget * 0.33
    elif args.preset == "k2_ink_fast":
        b0 = total_budget * 0.50
        b1 = total_budget * 0.50
        b2 = 0.0
    else:
        b0 = total_budget * float(args.m0_frac)
        b1 = total_budget * (1.0 - float(args.m0_frac))
        b2 = 0.0

    shared_holdout_path = os.path.join(cal_dir, "shared_holdout.json")
    retok_manifest_path = os.path.join(cal_dir, "retok_manifest.json")

    def _make_ink_argv(
        *,
        seed_offset: int,
        layers: int,
        hidden: int,
        mlp_dim: int,
        heads: int,
        kv_heads: int,
        ngram_orders: str,
        ngram_prime_offset: int,
        budget_s: float,
        weights_file: str,
        cfg_file: str,
        is_first: bool,
        save_cal: bool,
        attn_res_block: int | None = None,
        ar_reset_boundary: int | None = None,
        full_attn_offset: int | None = None,
        lr_mult: float = 1.0,
        stage2_end: float = 0.72,
        keep_extra_cache: bool = False,
    ) -> list[str]:
        arb = int(args.ink_attn_res_block if attn_res_block is None else attn_res_block)
        arst = int(args.ink_ar_reset_boundary if ar_reset_boundary is None else ar_reset_boundary)
        fao = int(args.ink_full_attn_offset if full_attn_offset is None else full_attn_offset)
        av = [
            "--data", args.data,
            "--out", args.out,
            "--seed", str(int(args.seed) + int(seed_offset)),
            "--lr_mult", str(float(lr_mult)),
            "--stage2_end", str(float(stage2_end)),
            "--holdout_seed", str(int(args.seed)),
            "--holdout_docs", str(args.holdout_docs),
            "--seq_len", str(256 if smoke else args.seq_len),
            "--batch", str(2 if smoke else args.batch),
            "--layers", str(6 if smoke else layers),
            "--hidden", str(128 if smoke else hidden),
            "--mlp_dim", str(256 if smoke else mlp_dim),
            "--heads", str(4 if smoke else heads),
            "--kv_heads", str(2 if smoke else kv_heads),
            "--head_dim", str(32 if smoke else 64),
            "--attn_res_block", str(3 if smoke else arb),
            "--ar_reset_boundary", str(arst),
            "--full_attn_offset", str(fao),
            "--fourier_rel_near", str(int(args.ink_fourier_rel_near)),
            "--fourier_rel_freqs", str(int(args.ink_fourier_rel_freqs)),
            "--win_mode", str(args.ink_win_mode),
            "--qmc_gamma", str(float(args.ink_qmc_gamma)),
            "--qmc_alpha", str(float(args.ink_qmc_alpha)),
            "--argdense_k", str(int(args.ink_argdense_k)),
            "--wsd_decay", str(float(args.ink_wsd_decay)),
            "--loop_passes", "1",
            "--ngram_mem", str(int(args.ink_ngram_mem)),
            "--ngram_orders", str(ngram_orders),
            "--ngram_heads", "2",
            "--ngram_rows", str(1024 if smoke else 32768),
            "--ngram_dim", str(32 if smoke else 128),
            "--ngram_inject", "source",
            "--ngram_init_std", str(args.ink_ngram_init_std),
            "--ngram_prime_offset", str(int(ngram_prime_offset)),
            "--lexmix_mode", str(args.ink_lexmix_mode),
            "--lexmix_gate_dim", str(args.ink_lexmix_gate_dim),
            "--lexmix_gate_bias", str(args.ink_lexmix_gate_bias),
            "--use_smear", str(args.ink_use_smear),
            "--use_sublayer_scale", str(args.ink_use_sublayer_scale),
            "--attn_out_scale_init", str(args.ink_attn_scale_init),
            "--mlp_out_scale_init", str(args.ink_mlp_scale_init),
            "--mlp_down_radius", str(args.ink_mlp_down_radius),
            "--use_canon_q", "0",
            "--use_canon_mlp", "0",
            "--logit_softcap", str(args.ink_logit_softcap),
            "--z_loss", str(float(args.ink_z_loss)),
            "--stage3_double_batch", str(int(args.ink_stage3_double_batch)),
            "--stage3_grad_accum", str(int(args.ink_stage3_grad_accum)),
            "--use_head_bias", str(int(args.ink_use_head_bias)),
            "--head_bias_mass", str(float(args.ink_head_bias_mass)),
            "--args_bias_repo_balance", str(int(args.ink_args_bias_repo_balance)),
            "--cal_head_temp", "0",
            "--extra_curated", str(0 if smoke else 1),
            "--keep_extra_cache", "1" if (keep_extra_cache and not smoke) else "0",
            "--target_train_wall", str(round(float(budget_s), 1)),
            "--compile", str(0 if smoke else args.compile),
            "--preflight", str(0 if smoke else 1),
            "--keep_ddp_alive", "1",
            "--weights_file", str(weights_file),
            "--cfg_file", str(cfg_file),
        ]
        if is_first:
            av += [
                "--save_holdout_path", shared_holdout_path,
                "--save_retok_manifest", retok_manifest_path,
            ]
        else:
            av += [
                "--load_tok_path", tok_path,
                "--load_holdout_path", shared_holdout_path,
                "--load_retok_manifest", retok_manifest_path,
            ]
        if save_cal:
            av += ["--save_cal_dir", cal_dir]
        if smoke:
            av += ["--max_steps", str(args.max_steps or 6), "--target_vocab", "2048", "--tok_fit_docs", "64", "--log_every", "3"]
        elif args.max_steps > 0:
            av += ["--max_steps", str(args.max_steps)]
        return av

    try:
        if args.preset == "k2_ink_fast":
            # Pure 1-pass Inkling 2 Mini K=2 fast-lane preset:
            # M0 = 18L x 1024D H=16/4 Inkling2-Hydra(2,3) + M1 = 12L x 1280D H=20/4 Wide Inkling2-Hydra(2,3,4)
            argv_i0 = _make_ink_argv(
                seed_offset=202,
                layers=int(args.ink_layers),
                hidden=int(args.ink_hidden),
                mlp_dim=int(args.ink_mlp_dim),
                heads=16,
                kv_heads=4,
                ngram_orders="2,3",
                ngram_prime_offset=0,
                budget_s=b0,
                weights_file="member_0.pt",
                cfg_file="member_0.json",
                is_first=True,
                save_cal=True,
                keep_extra_cache=True,
            )
            if rank == 0:
                print(f"[xfamily] === Member 0: Inkling2-Hydra-18L (budget={b0:.1f}s) ===", flush=True)
            TI._run_main(argv_i0)
            _reset_member_compile_state()
            if use_ddp and dist.is_initialized():
                dist.barrier()

            elapsed_i0 = time.perf_counter() - t0
            if use_ddp and dist.is_initialized():
                _ei0_box = [float(elapsed_i0)]
                dist.broadcast_object_list(_ei0_box, src=0)
                elapsed_i0 = float(_ei0_box[0])
            b1_eff = max(60.0, float(args.target_train_wall) - elapsed_i0 - cal_reserve)
            argv_i1 = _make_ink_argv(
                seed_offset=303,
                layers=int(args.ink_m2_layers),
                hidden=int(args.ink_m2_hidden),
                mlp_dim=int(args.ink_m2_mlp_dim),
                heads=int(args.ink_m2_heads),
                kv_heads=int(args.ink_m2_kv_heads),
                ngram_orders=str(args.ink_m2_ngram_orders),
                ngram_prime_offset=8,
                budget_s=b1_eff,
                weights_file="member_1.pt",
                cfg_file="member_1.json",
                is_first=False,
                save_cal=False,
                attn_res_block=int(args.ink_m2_attn_res_block),
                ar_reset_boundary=int(args.ink_m2_ar_reset_boundary),
                full_attn_offset=int(args.ink_m2_full_attn_offset),
                lr_mult=float(args.ink_m2_lr_mult),
                stage2_end=float(args.ink_m2_stage2_end),
            )
            if rank == 0:
                print(
                    f"[xfamily] === Member 1: Inkling2-Hydra-Wide{args.ink_m2_layers}L "
                    f"(D={args.ink_m2_hidden}, H={args.ink_m2_heads}/{args.ink_m2_kv_heads}, "
                    f"lr_mult={args.ink_m2_lr_mult}, ar_rst={args.ink_m2_ar_reset_boundary}, off={args.ink_m2_full_attn_offset}, "
                    f"budget={b1_eff:.1f}s, elapsed_m0={elapsed_i0:.1f}s) ===",
                    flush=True,
                )
            TI._run_main(argv_i1)
            _reset_member_compile_state()
            if use_ddp and dist.is_initialized():
                dist.barrier()
            member_cfgs = [
                ("inkling2", "member_0.pt", "member_0.json"),
                ("inkling2", "member_1.pt", "member_1.json"),
            ]
        else:
            # ------------------------------------------------------------------
            # Member 0: MHGAU-24L (runs pre-CUDA 64-worker fork FIRST -> initializes NCCL -> keeps DDP alive)
            # ------------------------------------------------------------------
            if smoke:
                m0_spec = [{
                    "name": "m0_mhgau_smoke",
                    "layers": 4, "hidden": 128, "mlp_dim": 256, "heads": 4, "kv_heads": 4,
                    "head_dim": 32, "rope_dim": 16, "window_schedule": "64,-1",
                    "seed": int(args.seed) + 101, "lr_mult": 0.90, "budget_frac": 1.0,
                }]
            else:
                m0_spec = [{
                    "name": "m0_mhgau_deep24_d1024_m2560",
                    "layers": 24, "hidden": 1024, "mlp_dim": 2560, "heads": 16, "kv_heads": 16,
                    "head_dim": 64, "rope_dim": 32, "window_schedule": "1024,2048,4096,2048,8192,-1",
                    "seed": int(args.seed) + 101, "lr_mult": 0.85, "budget_frac": 1.0,
                    "extra_s1": [0.38, 0.22, 0.40],
                }]

            argv_m0 = [
                "--data", args.data,
                "--out", args.out,
                "--seed", str(args.seed),
                "--seq_len", str(256 if smoke else args.seq_len),
                "--batch", str(2 if smoke else args.batch),
                "--members_json", json.dumps(m0_spec),
                "--target_train_wall", str(round(b0, 1)),
                "--val_docs", str(8 if smoke else args.holdout_docs),
                "--use_extra", str(0 if smoke else 1),
                "--compile", str(0 if smoke else args.compile),
                "--keep_ddp_alive", "1",
                "--weights_file", "member_0.pt",
                "--cfg_file", "member_0.json",
                "--eval_milestones", "",
                "--seen_eval_docs", "0",
                "--save_holdout_path", shared_holdout_path,
                "--save_retok_manifest", retok_manifest_path,
            ]
            if smoke:
                argv_m0 += [
                    "--max_steps", str(args.max_steps or 6),
                    "--target_vocab", "2048",
                    "--tok_fit_docs", "64",
                    "--log_every", "3",
                ]
            elif args.max_steps > 0:
                argv_m0 += ["--max_steps", str(args.max_steps)]

            if rank == 0:
                print(f"[xfamily] === Member 0: MHGAU (budget={b0:.1f}s) ===", flush=True)
            TM._run_main(argv_m0)
            _reset_member_compile_state()
            if use_ddp and dist.is_initialized():
                dist.barrier()

            # ------------------------------------------------------------------
            # Member 1: 1-pass Inkling2-Hydra-18L (reuses custom_tok.json + retok + NCCL + exact holdout_seed)
            # ------------------------------------------------------------------
            elapsed_m0 = time.perf_counter() - t0
            if use_ddp and dist.is_initialized():
                _em0_box = [float(elapsed_m0)]
                dist.broadcast_object_list(_em0_box, src=0)
                elapsed_m0 = float(_em0_box[0])
            if args.preset == "k3_6h":
                rem_after_m0 = max(120.0, float(args.target_train_wall) - elapsed_m0 - cal_reserve)
                b1_eff = rem_after_m0 * 0.51
            else:
                b1_eff = max(60.0, float(args.target_train_wall) - elapsed_m0 - cal_reserve)

            argv_m1 = _make_ink_argv(
                seed_offset=202,
                layers=int(args.ink_layers),
                hidden=int(args.ink_hidden),
                mlp_dim=int(args.ink_mlp_dim),
                heads=16,
                kv_heads=4,
                ngram_orders="2,3",
                ngram_prime_offset=0,
                budget_s=b1_eff,
                weights_file="member_1.pt",
                cfg_file="member_1.json",
                is_first=False,
                save_cal=True,
                keep_extra_cache=(args.preset == "k3_6h"),
            )
            if rank == 0:
                print(f"[xfamily] === Member 1: Inkling2-Hydra (budget={b1_eff:.1f}s, elapsed_m0={elapsed_m0:.1f}s) ===", flush=True)
            TI._run_main(argv_m1)
            _reset_member_compile_state()
            if use_ddp and dist.is_initialized():
                dist.barrier()

            # Optional Member 2 for K=3 6h preset (Wide-12L x D=1536 Inkling2-Hydra, lr_mult=0.86, blk=3, off=5, staggered stage2_end=0.76)
            member_cfgs = [("mhgau", "member_0.pt", "member_0.json"), ("inkling2", "member_1.pt", "member_1.json")]
            if args.preset == "k3_6h":
                elapsed_m1 = time.perf_counter() - t0
                if use_ddp and dist.is_initialized():
                    _em1_box = [float(elapsed_m1)]
                    dist.broadcast_object_list(_em1_box, src=0)
                    elapsed_m1 = float(_em1_box[0])
                b2_eff = max(60.0, float(args.target_train_wall) - elapsed_m1 - cal_reserve)
                argv_m2 = _make_ink_argv(
                    seed_offset=303,
                    layers=int(args.ink_m2_layers),
                    hidden=int(args.ink_m2_hidden),
                    mlp_dim=int(args.ink_m2_mlp_dim),
                    heads=int(args.ink_m2_heads),
                    kv_heads=int(args.ink_m2_kv_heads),
                    ngram_orders=str(args.ink_m2_ngram_orders),
                    ngram_prime_offset=8,
                    budget_s=b2_eff,
                    weights_file="member_2.pt",
                    cfg_file="member_2.json",
                    is_first=False,
                    save_cal=False,
                    attn_res_block=int(args.ink_m2_attn_res_block),
                    ar_reset_boundary=int(args.ink_m2_ar_reset_boundary),
                    full_attn_offset=int(args.ink_m2_full_attn_offset),
                    lr_mult=float(args.ink_m2_lr_mult),
                    stage2_end=float(args.ink_m2_stage2_end),
                )
                if rank == 0:
                    print(
                        f"[xfamily] === Member 2: Inkling2-Hydra-Wide{args.ink_m2_layers}L "
                        f"(D={args.ink_m2_hidden}, H={args.ink_m2_heads}/{args.ink_m2_kv_heads}, "
                        f"lr_mult={args.ink_m2_lr_mult}, blk={args.ink_m2_attn_res_block}, "
                        f"ar_rst={args.ink_m2_ar_reset_boundary}, off={args.ink_m2_full_attn_offset}, s2_end={args.ink_m2_stage2_end}, "
                        f"ng={args.ink_m2_ngram_orders}, budget={b2_eff:.1f}s) ===",
                        flush=True,
                    )
                TI._run_main(argv_m2)
                member_cfgs.append(("inkling2", "member_2.pt", "member_2.json"))
                _reset_member_compile_state()
                if use_ddp and dist.is_initialized():
                    dist.barrier()

        # ------------------------------------------------------------------
        # Joint Cross-Family OOS Calibration + Final config.json Export
        # ------------------------------------------------------------------
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0"))) if torch.cuda.is_available() else torch.device("cpu")
        member_records = []
        member_summaries = []
        tok_src_path = ""
        for fam, wfile, cfile in member_cfgs:
            with open(os.path.join(args.out, cfile), "r", encoding="utf-8") as f:
                mc = json.load(f)
            if not tok_src_path:
                tok_src_path = mc.get("tokenizer_path", "")
            member_records.append({
                "family": fam,
                "weights_file": wfile,
                "model": mc["model"],
            })
            member_summaries.append({
                "family": fam,
                "weights_file": wfile,
                "train_summary": mc.get("train_summary", {}),
            })

        cal_path = os.path.join(cal_dir, "cal_holdout.pt")
        ens_w, ens_t, ens_bg, mem_id_taus, ens_id_tau, cal_info = calibrate_cross_family_ensemble(
            args.out, member_records, cal_path, device, rank, world, use_ddp,
            smoke=smoke, fit_id_tau=bool(args.cal_id_tau),
        )

        if use_ddp and dist.is_initialized():
            dist.barrier()

        cfg_err = None
        if rank == 0:
            try:
                mem_tau_files = []
                for ki, mvec in enumerate(mem_id_taus):
                    if mvec is not None:
                        mfn = f"member_{ki}_id_inv_tau.pt"
                        torch.save(mvec.detach().cpu().to(torch.float32).contiguous(), os.path.join(args.out, mfn))
                        mem_tau_files.append(mfn)
                    else:
                        mem_tau_files.append(None)
                ens_tau_file = None
                if ens_id_tau is not None:
                    ens_tau_file = "ens_id_inv_tau.pt"
                    torch.save(ens_id_tau.detach().cpu().to(torch.float32).contiguous(), os.path.join(args.out, ens_tau_file))

                ens_cfg_out = {
                    "members": member_records,
                    "weights": ens_w,
                    "inv_temps": ens_t,
                    "beta_geo": float(ens_bg),
                    "seq_len": int(256 if smoke else args.seq_len),
                    "calibration": cal_info,
                }
                if any(f is not None for f in mem_tau_files):
                    ens_cfg_out["member_id_inv_tau_files"] = mem_tau_files
                if ens_tau_file is not None:
                    ens_cfg_out["ens_id_inv_tau_file"] = ens_tau_file

                cfg_out = {
                    "model": member_records[0]["model"],
                    "tokenizer_path": tok_src_path,
                    "ensemble": ens_cfg_out,
                    "train_summary": {
                        "preset": args.preset,
                        "k_members": len(member_records),
                        "wall_s": round(time.perf_counter() - t0, 2),
                        "members": member_summaries,
                        "ensemble_cal": cal_info,
                    },
                }
                with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                    json.dump(cfg_out, f, indent=2)
                print(
                    f"[xfamily][done] K={len(member_records)} wall={time.perf_counter()-t0:.1f}s "
                    f"weights={ens_w} inv_temps={ens_t} beta_geo={ens_bg} "
                    f"mem_id_tau={[f is not None for f in mem_tau_files]} ens_id_tau={ens_tau_file is not None} "
                    f"cal={cal_info}",
                    flush=True,
                )
            except Exception as exc:
                traceback.print_exc()
                cfg_err = repr(exc)
        if use_ddp and dist.is_initialized():
            _ce_box = [cfg_err]
            dist.broadcast_object_list(_ce_box, src=0)
            cfg_err = _ce_box[0]
        if cfg_err is not None:
            raise RuntimeError(f"rank-0 final config.json write failed: {cfg_err}")
    finally:
        # Synchronize ALL ranks and destroy process group BEFORE rank-0 GPFS temp-dir cleanup!
        if use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        if rank == 0:
            if os.path.isfile(retok_manifest_path):
                try:
                    with open(retok_manifest_path, "r", encoding="utf-8") as _rmf:
                        _rdir = str(json.load(_rmf).get("retok_tmp_dir") or "")
                    if _rdir and os.path.isdir(_rdir):
                        _eref = os.path.join(_rdir, "extra_curated_ref.json")
                        if os.path.isfile(_eref):
                            try:
                                with open(_eref, "r", encoding="utf-8") as _ef:
                                    _edir = str(json.load(_ef).get("extra_dir") or "")
                                if _edir and os.path.isdir(_edir):
                                    shutil.rmtree(_edir, ignore_errors=True)
                            except Exception:
                                pass
                        shutil.rmtree(_rdir, ignore_errors=True)
                except Exception:
                    pass
            try:
                shutil.rmtree(cal_dir, ignore_errors=True)
            except Exception:
                pass


if __name__ == "__main__":
    main()
